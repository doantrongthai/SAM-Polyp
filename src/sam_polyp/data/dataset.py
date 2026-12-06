"""PyTorch dataset loader for leak-free 1-shot & segmentation evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class PolypSplitDataset(Dataset):
    """Canonical Polyp segmentation dataset backed by versioned split CSV manifests.

    Enforces:
      - Explicit split selection (`"val"` or `"test"`).
      - Exclusion of the active 1-shot `support_id` from query iteration when both reside in `val`.
      - Binary mask loading thresholded explicitly (`mask > 127`) to handle JPEG masks cleanly.
    """

    def __init__(
        self,
        data_root: str | Path,
        splits_dir: str | Path,
        dataset_name: str,
        split: str = "test",
        exclude_canonical_ids: set[str] | None = None,
        max_samples: int | None = None,
    ) -> None:
        if split not in ("val", "test", "all"):
            raise ValueError(f"split must be 'val', 'test', or 'all', got {split!r}")

        self.data_root = Path(data_root) / dataset_name
        split_csv = Path(splits_dir) / f"{dataset_name}_splits.csv"
        if not split_csv.exists():
            raise FileNotFoundError(f"Split manifest not found: {split_csv}")

        df = pd.read_csv(split_csv)
        if split != "all":
            df = df[df["split"] == split].copy()
        if exclude_canonical_ids:
            df = df[~df["canonical_id"].isin(exclude_canonical_ids)].copy()

        df = df.sort_values("canonical_id").reset_index(drop=True)
        if max_samples is not None:
            df = df.iloc[: int(max_samples)].copy()

        self.records: list[dict[str, Any]] = df.to_dict("records")

    @classmethod
    def get_support_item(
        cls,
        data_root: str | Path,
        splits_dir: str | Path,
        dataset_name: str,
        seed_index: int = 0,
    ) -> dict[str, Any]:
        """Return deterministic 1-shot support image & binary mask for `seed_{seed_index}`."""
        split_csv = Path(splits_dir) / f"{dataset_name}_splits.csv"
        df = pd.read_csv(split_csv)
        role = f"seed_{int(seed_index)}"
        match = df[df["support_seed_role"] == role]
        if len(match) != 1:
            raise ValueError(f"Expected 1 support row for role={role} in {split_csv}, got {len(match)}")
        row = match.iloc[0].to_dict()
        return cls._load_pair(Path(data_root) / dataset_name, row)

    @staticmethod
    def _load_pair(ds_root: Path, row: dict[str, Any]) -> dict[str, Any]:
        img_path = ds_root / str(row["img_relpath"])
        msk_path = ds_root / str(row["mask_relpath"])
        if not img_path.exists():
            raise FileNotFoundError(f"Missing image: {img_path}")
        if not msk_path.exists():
            raise FileNotFoundError(f"Missing mask: {msk_path}")

        image = Image.open(img_path).convert("RGB")
        mask_arr = (np.asarray(Image.open(msk_path).convert("L")) > 127).astype(np.uint8)
        return {
            "canonical_id": str(row["canonical_id"]),
            "cluster_id": str(row["cluster_id"]),
            "split": str(row["split"]),
            "image_pil": image,
            "image_np": np.asarray(image, dtype=np.uint8),
            "mask_np": mask_arr,
            "img_path": str(img_path),
            "mask_path": str(msk_path),
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._load_pair(self.data_root, self.records[idx])
