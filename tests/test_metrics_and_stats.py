"""Unit tests for segmentation metrics and statistical testing helpers."""

from __future__ import annotations

import math
import numpy as np
import pytest

from sam_polyp.metrics import (
    binarize_mask,
    compute_sample_metrics,
    paired_bootstrap_ci,
    paired_wilcoxon_test,
    summarize_across_seeds,
)


def test_binarize_uint8_and_jpeg_artifacts() -> None:
    arr = np.array([[0, 12, 127, 128, 245, 255]], dtype=np.uint8)
    out = binarize_mask(arr, threshold=0.5)
    assert out.dtype == bool
    assert out.tolist() == [[False, False, False, True, True, True]]


def test_compute_metrics_perfect_and_partial() -> None:
    gt = np.array([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=np.uint8) * 255
    pred_perfect = gt.copy()
    m = compute_sample_metrics(pred_perfect, gt, pred_score=pred_perfect / 255.0)
    assert m["dice"] == pytest.approx(1.0)
    assert m["iou"] == pytest.approx(1.0)
    assert m["auc_pr"] == pytest.approx(1.0)
    assert m["mae"] == pytest.approx(0.0)

    pred_half = np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
    m2 = compute_sample_metrics(pred_half, gt)
    # TP=2, FP=0, FN=2 -> Dice = 4 / 6, IoU = 2 / 4 = 0.5
    assert m2["dice"] == pytest.approx(2.0 / 3.0)
    assert m2["iou"] == pytest.approx(0.5)
    assert m2["recall"] == pytest.approx(0.5)
    assert m2["precision"] == pytest.approx(1.0)
    assert math.isnan(m2["auc_pr"])


def test_compute_metrics_empty_gt_abstention() -> None:
    gt = np.zeros((8, 8), dtype=np.uint8)
    m_good = compute_sample_metrics(np.zeros((8, 8), dtype=np.uint8), gt)
    assert m_good["dice"] == 1.0
    assert m_good["frame_fp"] == 0.0

    pred_fp = np.zeros((8, 8), dtype=np.uint8)
    pred_fp[0, 0] = 255
    m_bad = compute_sample_metrics(pred_fp, gt)
    assert m_bad["dice"] == 0.0
    assert m_bad["frame_fp"] == 1.0


def test_seed_summary_and_wilcoxon() -> None:
    summary = summarize_across_seeds([0.80, 0.82, 0.84, 0.81, 0.83])
    assert summary["n"] == 5
    assert summary["mean"] == pytest.approx(0.82)
    assert summary["ci_low"] < summary["mean"] < summary["ci_high"]

    a = [0.81, 0.82, 0.83, 0.84, 0.85, 0.86]
    b = [0.75, 0.76, 0.77, 0.78, 0.79, 0.80]
    w = paired_wilcoxon_test(a, b)
    assert w["mean_diff"] == pytest.approx(0.06)
    assert w["p_value"] < 0.05

    ci = paired_bootstrap_ci(a, b)
    assert ci["ci_low"] == pytest.approx(0.06)
    assert ci["ci_high"] == pytest.approx(0.06)
