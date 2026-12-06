"""Dataset downloading, SHA256 verification, and canonical extraction utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
from typing import Any
import zipfile

from PIL import Image
import numpy as np


def compute_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA256 hex digest of a file sequentially without loading it all into RAM."""
    h = hashlib.sha256()
    with Path(file_path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def verify_zip_checksums(zip_dir: str | Path, expected_sha256: dict[str, str]) -> dict[str, str]:
    """Verify SHA256 checksums of all configured dataset archives."""
    zdir = Path(zip_dir)
    verified: dict[str, str] = {}
    for filename, expected in expected_sha256.items():
        fp = zdir / filename
        if not fp.exists():
            raise FileNotFoundError(f"Missing expected archive: {fp}")
        actual = compute_sha256(fp)
        if actual.lower() != expected.lower():
            raise ValueError(
                f"SHA256 mismatch for {filename}: expected {expected}, got {actual}"
            )
        verified[filename] = actual
    return verified


def download_from_huggingface(
    repo_id: str,
    target_zip_dir: str | Path,
    filenames: list[str],
    token: str | None = None,
) -> Path:
    """Download pinned dataset zip files from Hugging Face Hub into `target_zip_dir`."""
    from huggingface_hub import hf_hub_download

    out_dir = Path(target_zip_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in filenames:
        cached_path = hf_hub_download(
            repo_id=repo_id,
            filename=fn,
            repo_type="dataset",
            token=token,
            local_dir=str(out_dir),
        )
        if not Path(cached_path).exists():
            raise FileNotFoundError(f"Failed downloading {fn} from {repo_id}")
    return out_dir


def extract_canonical_dataset(
    zip_path: str | Path,
    dataset_name: str,
    out_dir: str | Path,
    mask_binarize_threshold: int = 127,
) -> dict[str, Any]:
    """Extract an archive's image/mask pairs into `<out_dir>/<dataset_name>/{images,masks}`.

    Handles both flat `images/masks` layouts (Kvasir-SEG) and MedCLIPSeg `{Train,Val,Test}_Folder/{img,label}`
    layouts, preserving raw filenames per split via `<split>__<stem>` prefixes so stem collisions across
    raw folders never overwrite silently, and binarizes JPEG/anti-aliased masks cleanly to `{0, 255}` PNGs.
    """
    zpath = Path(zip_path)
    ds_root = Path(out_dir) / dataset_name
    img_out = ds_root / "images"
    msk_out = ds_root / "masks"
    if ds_root.exists():
        shutil.rmtree(ds_root)
    img_out.mkdir(parents=True, exist_ok=True)
    msk_out.mkdir(parents=True, exist_ok=True)

    imgs_by_key: dict[tuple[str, str], str] = {}
    masks_by_key: dict[tuple[str, str], str] = {}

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
                masks_by_key[key] = member
            elif "/img/" in nl or "/images/" in nl:
                imgs_by_key[key] = member

        common_keys = sorted(set(imgs_by_key) & set(masks_by_key))
        written = 0
        for raw_split, stem in common_keys:
            canonical_id = stem if raw_split == "all" else f"{raw_split}__{stem}"
            img_member = imgs_by_key[(raw_split, stem)]
            msk_member = masks_by_key[(raw_split, stem)]

            img_ext = Path(img_member).suffix.lower()
            with zf.open(img_member) as src, (img_out / f"{canonical_id}{img_ext}").open("wb") as dst:
                shutil.copyfileobj(src, dst)

            with zf.open(msk_member) as msrc:
                mask_img = Image.open(msrc).convert("L")
                mask_arr = (np.asarray(mask_img) > mask_binarize_threshold).astype(np.uint8) * 255
                Image.fromarray(mask_arr, mode="L").save(msk_out / f"{canonical_id}.png")
            written += 1

    return {
        "dataset": dataset_name,
        "zip_path": str(zpath),
        "extracted_pairs": written,
        "img_only": len(set(imgs_by_key) - set(masks_by_key)),
        "mask_only": len(set(masks_by_key) - set(imgs_by_key)),
    }
