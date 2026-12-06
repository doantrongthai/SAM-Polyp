"""Stage 2 unit tests: split integrity, leakage checks, checksum verification, and dataset extraction."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

from PIL import Image
import numpy as np
import pandas as pd
import pytest

from sam_polyp.data import PolypSplitDataset, extract_canonical_dataset
from sam_polyp.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = REPO_ROOT / "splits"
CFG_PATH = REPO_ROOT / "configs" / "datasets.yaml"


def test_split_checksums_and_schema() -> None:
    cfg = load_config(CFG_PATH)
    checksum_file = SPLITS_DIR / "checksums.sha256"
    assert checksum_file.exists(), "splits/checksums.sha256 missing; run prepare_data --build-splits"

    recorded: dict[str, str] = {}
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sha, rel = line.split(None, 1)
        recorded[rel.strip()] = sha

    for ds_key in cfg["datasets"]:
        csv_path = SPLITS_DIR / f"{ds_key}_splits.csv"
        assert csv_path.exists()
        actual_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        assert recorded.get(f"splits/{csv_path.name}") == actual_sha

        df = pd.read_csv(csv_path)
        expected_cols = {
            "dataset",
            "canonical_id",
            "img_md5",
            "dhash64",
            "cluster_id",
            "split",
            "support_seed_role",
            "mask_fg_pixels",
        }
        assert expected_cols.issubset(df.columns)


def test_zero_leakage_across_val_test_and_supports() -> None:
    cfg = load_config(CFG_PATH)
    n_seeds = int(cfg["splitting"]["n_support_seeds"])

    for ds_key in cfg["datasets"]:
        df = pd.read_csv(SPLITS_DIR / f"{ds_key}_splits.csv")
        val_df = df[df["split"] == "val"]
        test_df = df[df["split"] == "test"]
        assert len(val_df) > 0 and len(test_df) > 0

        # Zero overlap of canonical IDs, MD5s, cluster IDs, or exact dHash64 across val and test
        assert set(val_df["canonical_id"]).isdisjoint(set(test_df["canonical_id"]))
        assert set(val_df["img_md5"]).isdisjoint(set(test_df["img_md5"]))
        assert set(val_df["cluster_id"]).isdisjoint(set(test_df["cluster_id"]))
        assert set(val_df["dhash64"].astype(str)).isdisjoint(set(test_df["dhash64"].astype(str)))

        # Every support seed must live in val (strictly disjoint from test!) with foreground pixels
        sup_df = df[df["support_seed_role"].fillna("").str.startswith("seed_")]
        assert len(sup_df) == n_seeds
        assert (sup_df["split"] == "val").all()
        assert (sup_df["mask_fg_pixels"] > 0).all()


def test_cross_dataset_overlap_disclosure() -> None:
    audit = json.loads((SPLITS_DIR / "duplicate_audit_report.json").read_text(encoding="utf-8"))
    overlap = audit["cross_dataset_md5_overlap"]
    assert overlap.get("colondb__vs__cvc300") == 58

    cfg = load_config(CFG_PATH)
    assert cfg["datasets"]["cvc300"]["include_in_main_avg"] is False
    assert cfg["datasets"]["cvc300"]["subset_of"] == "colondb"


def test_extract_and_loader_roundtrip(tmp_path: Path) -> None:
    # Build synthetic MedCLIPSeg-style archive with JPEG artifacted mask & PNG image
    zpath = tmp_path / "mini.zip"
    img_arr = np.full((32, 32, 3), 80, dtype=np.uint8)
    msk_arr = np.zeros((32, 32), dtype=np.uint8)
    msk_arr[8:24, 8:24] = 250
    msk_arr[0, 0] = 20  # low-level JPEG compression noise below threshold 127

    with zipfile.ZipFile(zpath, "w") as zf:
        for split_folder, name in [("Train_Folder", "s01"), ("Test_Folder", "q01")]:
            ibuf = io.BytesIO()
            Image.fromarray(img_arr).save(ibuf, format="PNG")
            mbuf = io.BytesIO()
            Image.fromarray(msk_arr, mode="L").save(mbuf, format="JPEG", quality=85)
            zf.writestr(f"mini/{split_folder}/img/{name}.png", ibuf.getvalue())
            zf.writestr(f"mini/{split_folder}/label/{name}.jpeg", mbuf.getvalue())

    out_dir = tmp_path / "extracted"
    stats = extract_canonical_dataset(zpath, "mini", out_dir, mask_binarize_threshold=127)
    assert stats["extracted_pairs"] == 2

    # Create tiny synthetic splits CSV matching extracted files
    sdir = tmp_path / "splits"
    sdir.mkdir()
    pd.DataFrame(
        [
            {
                "dataset": "mini",
                "canonical_id": "Train_Folder__s01",
                "img_relpath": "images/Train_Folder__s01.png",
                "mask_relpath": "masks/Train_Folder__s01.png",
                "cluster_id": "c0",
                "split": "val",
                "support_seed_role": "seed_0",
            },
            {
                "dataset": "mini",
                "canonical_id": "Test_Folder__q01",
                "img_relpath": "images/Test_Folder__q01.png",
                "mask_relpath": "masks/Test_Folder__q01.png",
                "cluster_id": "c1",
                "split": "test",
                "support_seed_role": "",
            },
        ]
    ).to_csv(sdir / "mini_splits.csv", index=False)

    sup = PolypSplitDataset.get_support_item(out_dir, sdir, "mini", seed_index=0)
    assert sup["canonical_id"] == "Train_Folder__s01"
    assert set(np.unique(sup["mask_np"]).tolist()) == {0, 1}

    ds_val_no_sup = PolypSplitDataset(
        out_dir, sdir, "mini", split="val", exclude_canonical_ids={sup["canonical_id"]}
    )
    assert len(ds_val_no_sup) == 0

    ds_test = PolypSplitDataset(out_dir, sdir, "mini", split="test")
    assert len(ds_test) == 1
    assert ds_test[0]["canonical_id"] == "Test_Folder__q01"
