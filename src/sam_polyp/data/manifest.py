"""Leak-free dataset audit, clustering, split generation, and canonical dataset loader."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any
import zipfile

from PIL import Image
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def compute_dhash64(image: Image.Image) -> int:
    """Compute a 64-bit grayscale difference hash (9x8 bilinear downsample)."""
    gray = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def _extract_numeric_id(raw_stem: str) -> int | None:
    return int(raw_stem) if raw_stem.isdigit() else None


def _build_scene_clusters(
    df: pd.DataFrame,
    rep_dhash_thresh: int,
    seq_adj_thresh: int,
    max_seq_len: int,
) -> list[str]:
    """Group visually near-duplicate images and consecutive colonoscopy frames without chaining.

    Uses bounded Union-Find over sample indices:
      1. Exact perceptual duplicates (dhash64 distance == 0) are always merged into one cluster.
      2. Numerically consecutive colonoscopy frames with adjacent dHash <= `seq_adj_thresh` merge up to
         `max_seq_len` samples per cluster.
      3. Remaining visually close frames (`dhash <= rep_dhash_thresh` to cluster anchor, component size
         bounded by `max_seq_len`) merge without single-linkage chaining.
    """
    n = len(df)
    if n == 0:
        return []

    records = df.to_dict("records")
    dhashes = [int(r["dhash64"]) for r in records]
    parent = list(range(n))
    comp_size = [1] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int, enforce_cap: bool = True) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if enforce_cap and comp_size[ra] + comp_size[rb] > max_seq_len:
            return
        if ra > rb:
            ra, rb = rb, ra
        parent[rb] = ra
        comp_size[ra] += comp_size[rb]

    # Pass 1: Merge all exact perceptual duplicates (dhash Hamming == 0) unconditionally.
    first_by_dhash: dict[int, int] = {}
    for i, dh in enumerate(dhashes):
        if dh in first_by_dhash:
            union(first_by_dhash[dh], i, enforce_cap=False)
        else:
            first_by_dhash[dh] = i

    # Pass 2: Consecutive numerical frame runs (ClinicDB / ColonDB video segments).
    numeric_indices = [
        (i, _extract_numeric_id(str(r["raw_stem"])))
        for i, r in enumerate(records)
        if _extract_numeric_id(str(r["raw_stem"])) is not None
    ]
    numeric_indices.sort(key=lambda x: x[1])  # type: ignore[arg-type]
    for k in range(len(numeric_indices) - 1):
        i_prev, num_prev = numeric_indices[k]
        i_curr, num_curr = numeric_indices[k + 1]
        if num_curr == num_prev + 1 and (dhashes[i_prev] ^ dhashes[i_curr]).bit_count() <= seq_adj_thresh:
            union(i_prev, i_curr, enforce_cap=True)

    # Pass 3: Bounded medoid merge for remaining non-consecutive near-duplicates.
    anchors: list[tuple[int, int]] = []  # (root_idx, dhash)
    for i, dh in enumerate(dhashes):
        root = find(i)
        if comp_size[root] >= max_seq_len:
            continue
        merged = False
        for anchor_root, anchor_dh in anchors:
            ar = find(anchor_root)
            if ar == root:
                merged = True
                break
            if (dh ^ anchor_dh).bit_count() <= rep_dhash_thresh and (comp_size[ar] + comp_size[root] <= max_seq_len):
                union(ar, root, enforce_cap=True)
                merged = True
                break
        if not merged and root == i:
            anchors.append((root, dh))

    root_to_serial: dict[int, int] = {}
    ds_name = str(records[0]["dataset"])
    out: list[str] = []
    for i in range(n):
        r = find(i)
        if r not in root_to_serial:
            root_to_serial[r] = len(root_to_serial)
        out.append(f"{ds_name}_c{root_to_serial[r]:04d}")
    return out


def inspect_archives_to_manifest(
    zip_dir: str | Path,
    datasets_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit all dataset archives directly from zip files without extracting to disk."""
    zdir = Path(zip_dir)
    prep = datasets_cfg["preprocessing"]
    thresh = int(prep["mask_binarize_threshold"])
    rows: list[dict[str, Any]] = []
    sha256_map: dict[str, str] = {}

    for ds_key, ds_info in datasets_cfg["datasets"].items():
        archive_name = ds_info["archive"]
        zpath = zdir / archive_name
        if not zpath.exists():
            raise FileNotFoundError(f"Missing archive: {zpath}")

        sha = hashlib.sha256(zpath.read_bytes()).hexdigest()
        expected_sha = ds_info.get("sha256")
        if expected_sha and sha.lower() != expected_sha.lower():
            raise ValueError(f"SHA256 mismatch for {archive_name}: expected {expected_sha}, got {sha}")
        sha256_map[archive_name] = sha

        imgs: dict[tuple[str, str], str] = {}
        masks: dict[tuple[str, str], str] = {}
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.namelist():
                if member.endswith("/") or member.lower().endswith((".xlsx", ".json", ".txt", ".csv")):
                    continue
                nl = member.lower()
                parts = member.split("/")
                stem = Path(parts[-1]).stem
                raw_split = (
                    parts[1]
                    if len(parts) > 2 and parts[1].lower() not in ("images", "masks")
                    else "all"
                )
                key = (raw_split, stem)
                if "/label/" in nl or "/masks/" in nl:
                    masks[key] = member
                elif "/img/" in nl or "/images/" in nl:
                    imgs[key] = member

            for raw_split, stem in sorted(set(imgs) & set(masks)):
                canonical_id = stem if raw_split == "all" else f"{raw_split}__{stem}"
                img_bytes = zf.read(imgs[(raw_split, stem)])
                msk_bytes = zf.read(masks[(raw_split, stem)])
                img_md5 = hashlib.md5(img_bytes).hexdigest()

                im = Image.open(io.BytesIO(img_bytes))
                mk = Image.open(io.BytesIO(msk_bytes)).convert("L")
                if im.size != mk.size:
                    raise ValueError(f"Dimension mismatch in {ds_key}/{canonical_id}: {im.size} vs {mk.size}")
                mk_bin = np.asarray(mk) > thresh
                fg_pixels = int(mk_bin.sum())
                total_pixels = int(mk_bin.size)

                rows.append(
                    {
                        "dataset": ds_key,
                        "archive": archive_name,
                        "canonical_id": canonical_id,
                        "raw_split": raw_split,
                        "raw_stem": stem,
                        "img_relpath": f"images/{canonical_id}{Path(imgs[(raw_split, stem)]).suffix.lower()}",
                        "mask_relpath": f"masks/{canonical_id}.png",
                        "width": int(im.size[0]),
                        "height": int(im.size[1]),
                        "img_md5": img_md5,
                        "dhash64": str(compute_dhash64(im)),
                        "mask_fg_pixels": fg_pixels,
                        "mask_fg_ratio": round(fg_pixels / max(total_pixels, 1), 6),
                        "is_empty_mask": int(fg_pixels == 0),
                    }
                )

    master_df = pd.DataFrame(rows)

    # Mark exact MD5 duplicates within each dataset (first canonical sorted stays unique representative)
    master_df = master_df.sort_values(["dataset", "canonical_id"]).reset_index(drop=True)
    master_df["is_within_ds_dup"] = master_df.duplicated(subset=["dataset", "img_md5"], keep="first").astype(int)

    # Mark cross-dataset exact MD5 overlap (`cvc300` vs `colondb`)
    colondb_md5s = set(master_df.loc[master_df["dataset"] == "colondb", "img_md5"])
    master_df["in_colondb_md5"] = (
        (master_df["dataset"] != "colondb") & master_df["img_md5"].isin(colondb_md5s)
    ).astype(int)

    # Assign zero-chaining scene clusters per dataset on unique MD5 records (propagated to duplicates)
    cluster_by_md5: dict[tuple[str, str], str] = {}
    for ds_key, grp in master_df[master_df["is_within_ds_dup"] == 0].groupby("dataset", sort=True):
        cids = _build_scene_clusters(
            grp.reset_index(drop=True),
            rep_dhash_thresh=int(prep["near_dup_rep_dhash_threshold"]),
            seq_adj_thresh=int(prep["sequential_adj_dhash_threshold"]),
            max_seq_len=int(prep["max_sequential_cluster_len"]),
        )
        for (_, row), cid in zip(grp.iterrows(), cids):
            cluster_by_md5[(str(ds_key), str(row["img_md5"]))] = cid

    master_df["cluster_id"] = [
        cluster_by_md5[(str(r["dataset"]), str(r["img_md5"]))] for _, r in master_df.iterrows()
    ]

    # Build leak-free summary audit dictionary
    audit = {
        "zip_sha256": sha256_map,
        "datasets": {},
        "cross_dataset_md5_overlap": {},
    }
    for ds_key, grp in master_df.groupby("dataset", sort=True):
        n_raw = int(len(grp))
        n_uniq = int((grp["is_within_ds_dup"] == 0).sum())
        n_clusters = int(grp["cluster_id"].nunique())
        cross_leak_raw = int(
            grp.groupby("img_md5")["raw_split"].nunique().gt(1).sum()
        )
        audit["datasets"][str(ds_key)] = {
            "raw_count": n_raw,
            "unique_md5_count": n_uniq,
            "within_ds_duplicates_removed": n_raw - n_uniq,
            "raw_md5_groups_leaking_across_raw_splits": cross_leak_raw,
            "scene_clusters": n_clusters,
            "empty_masks": int(grp["is_empty_mask"].sum()),
        }

    for ds_a in sorted(master_df["dataset"].unique()):
        for ds_b in sorted(master_df["dataset"].unique()):
            if ds_a >= ds_b:
                continue
            s_a = set(master_df.loc[master_df["dataset"] == ds_a, "img_md5"])
            s_b = set(master_df.loc[master_df["dataset"] == ds_b, "img_md5"])
            overlap = len(s_a & s_b)
            if overlap > 0:
                audit["cross_dataset_md5_overlap"][f"{ds_a}__vs__{ds_b}"] = overlap

    return master_df, audit


def generate_leak_free_splits(
    master_df: pd.DataFrame,
    splits_dir: str | Path,
    datasets_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Create cluster-disjoint `val` / `test` splits plus deterministic multi-seed 1-shot supports."""
    sdir = Path(splits_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    scfg = datasets_cfg["splitting"]
    seed = int(scfg["seed"])
    val_frac = float(scfg["val_fraction"])
    n_seeds = int(scfg["n_support_seeds"])
    min_fg = float(scfg["support_min_fg_ratio"])
    max_fg = float(scfg["support_max_fg_ratio"])

    summary: dict[str, Any] = {}
    split_sha256: dict[str, str] = {}

    for ds_key in sorted(datasets_cfg["datasets"]):
        sub = master_df[(master_df["dataset"] == ds_key) & (master_df["is_within_ds_dup"] == 0)].copy()
        sub = sub.sort_values("canonical_id").reset_index(drop=True)

        gss = GroupShuffleSplit(n_splits=1, test_size=1.0 - val_frac, random_state=seed)
        val_idx, test_idx = next(gss.split(sub, groups=sub["cluster_id"]))

        sub["split"] = ""
        sub.loc[val_idx, "split"] = "val"
        sub.loc[test_idx, "split"] = "test"

        # Deterministic support sampling strictly inside `val` clusters (zero overlap with `test`!)
        val_df = sub[sub["split"] == "val"]
        eligible = val_df[
            (val_df["mask_fg_ratio"] >= min_fg) & (val_df["mask_fg_ratio"] <= max_fg)
        ]
        if len(eligible) < n_seeds:
            eligible = val_df

        rng = np.random.default_rng(seed)
        # Sample one representative from distinct val clusters if possible
        chosen_rows: list[int] = []
        cluster_reps = (
            eligible.sort_values("canonical_id")
            .groupby("cluster_id", sort=True)
            .head(1)
            .index.to_numpy()
        )
        if len(cluster_reps) >= n_seeds:
            picked = rng.choice(cluster_reps, size=n_seeds, replace=False)
        else:
            picked = rng.choice(eligible.index.to_numpy(), size=n_seeds, replace=len(eligible) < n_seeds)
        chosen_rows = [int(i) for i in picked]

        sub["support_seed_role"] = ""
        for k, row_idx in enumerate(chosen_rows):
            sub.loc[row_idx, "support_seed_role"] = f"seed_{k}"

        out_csv = sdir / f"{ds_key}_splits.csv"
        sub.to_csv(out_csv, index=False, lineterminator="\n")
        split_sha256[out_csv.name] = hashlib.sha256(out_csv.read_bytes()).hexdigest()

        summary[ds_key] = {
            "unique_total": int(len(sub)),
            "val_count": int((sub["split"] == "val").sum()),
            "test_count": int((sub["split"] == "test").sum()),
            "val_clusters": int(sub.loc[sub["split"] == "val", "cluster_id"].nunique()),
            "test_clusters": int(sub.loc[sub["split"] == "test", "cluster_id"].nunique()),
            "support_ids": [str(sub.loc[idx, "canonical_id"]) for idx in chosen_rows],
        }

    master_csv = sdir / "master_manifest.csv"
    master_df.to_csv(master_csv, index=False, lineterminator="\n")
    split_sha256[master_csv.name] = hashlib.sha256(master_csv.read_bytes()).hexdigest()
    summary["split_csv_sha256"] = split_sha256
    return summary
