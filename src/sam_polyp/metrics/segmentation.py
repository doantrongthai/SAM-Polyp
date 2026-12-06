"""Standardized per-image segmentation metrics used uniformly across all methods."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def binarize_mask(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert raw probability or uint8 [0..255] mask to boolean array safely."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[0]
    if arr.dtype == bool:
        return arr
    if np.issubdtype(arr.dtype, np.integer) and arr.max() > 1:
        arr = arr.astype(np.float32) / 255.0
    return arr > threshold


def compute_sample_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    pred_score: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute per-image segmentation metrics with explicit empty-mask conventions.

    Convention when GT is empty:
      - If `pred` is also empty: Dice=1.0, IoU=1.0, FPR=0.0 (correct abstention).
      - If `pred` is non-empty: Dice=0.0, IoU=0.0, FPR=1.0 (false positive frame).
    """
    pred_bin = binarize_mask(pred_mask, threshold=threshold)
    gt_bin = binarize_mask(gt_mask, threshold=0.5)
    if pred_bin.shape != gt_bin.shape:
        raise ValueError(f"Shape mismatch: pred {pred_bin.shape} vs gt {gt_bin.shape}")

    gt_sum = int(gt_bin.sum())
    pred_sum = int(pred_bin.sum())
    mae = float(np.abs(pred_bin.astype(np.float32) - gt_bin.astype(np.float32)).mean())

    if gt_sum == 0:
        correct_empty = pred_sum == 0
        out = {
            "dice": 1.0 if correct_empty else 0.0,
            "iou": 1.0 if correct_empty else 0.0,
            "precision": 1.0 if correct_empty else 0.0,
            "recall": 1.0 if correct_empty else 0.0,
            "mae": mae,
            "is_empty_gt": 1.0,
            "frame_fp": 0.0 if correct_empty else 1.0,
            "auc_pr": float("nan"),
        }
        return out

    tp = float(np.logical_and(pred_bin, gt_bin).sum())
    fp = float(np.logical_and(pred_bin, ~gt_bin).sum())
    fn = float(np.logical_and(~pred_bin, gt_bin).sum())

    dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    auc_pr = float("nan")
    if pred_score is not None:
        score_arr = np.asarray(pred_score, dtype=np.float32)
        if score_arr.shape != gt_bin.shape:
            raise ValueError(f"Score shape mismatch: {score_arr.shape} vs gt {gt_bin.shape}")
        if gt_bin.min() != gt_bin.max():
            auc_pr = float(average_precision_score(gt_bin.ravel().astype(np.uint8), score_arr.ravel()))

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "mae": mae,
        "is_empty_gt": 0.0,
        "frame_fp": 0.0,
        "auc_pr": auc_pr,
    }
