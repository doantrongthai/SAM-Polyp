"""Stage 3 unit tests: model tensor shapes, losses, RPG-SAM vs SAM-Polyp ablations, and abstention."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sam_polyp.metrics import compute_sample_metrics
from sam_polyp.models import (
    SAMPolypConfig,
    SAMPolypSegmentor,
    StructureLoss,
    SyntheticFeatureEncoder,
    SyntheticMaskPredictor,
    soft_dice_loss,
)


def _make_polyp_sample(color_bg=(20, 40, 180), color_fg=(220, 50, 50), has_fg=True):
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :] = color_bg
    # Add realistic background fold/specular variation so negative frames aren't zero-variance constants
    img[4:20, 4:20] = tuple(min(255, c + 15) for c in color_bg)
    mask = np.zeros((64, 64), dtype=np.uint8)
    if has_fg:
        img[20:44, 20:44] = color_fg
        mask[20:44, 20:44] = 1
    return img, mask


def test_losses_correctness_and_gradients() -> None:
    targets = torch.zeros((2, 1, 32, 32))
    targets[:, :, 8:24, 8:24] = 1.0

    # Near-perfect logits should produce very small loss
    good_logits = torch.where(targets > 0.5, 8.0, -8.0).requires_grad_(True)
    bad_logits = torch.where(targets > 0.5, -8.0, 8.0).requires_grad_(True)

    d_good = soft_dice_loss(good_logits, targets)
    d_bad = soft_dice_loss(bad_logits, targets)
    assert d_good.item() < 0.01
    assert d_bad.item() > 0.95

    sl = StructureLoss()
    s_good = sl(good_logits, targets)
    s_bad = sl(bad_logits, targets)
    assert s_good.item() < s_bad.item()
    s_bad.backward()
    assert bad_logits.grad is not None and torch.isfinite(bad_logits.grad).all()


def test_sam_polyp_forward_shapes_and_positive_segmentation() -> None:
    enc = SyntheticFeatureEncoder(img_size=56, patch_size=14, feat_dim=32)
    pred = SyntheticMaskPredictor(sam_image_size=64)
    cfg = SAMPolypConfig(n_fg_prototypes=4, n_bg_prototypes=4, p_runs=3)

    seg = SAMPolypSegmentor(enc, pred, cfg)
    sup_img, sup_mask = _make_polyp_sample(has_fg=True)
    qry_img, qry_mask = _make_polyp_sample(has_fg=True)

    out = seg.predict_one_shot(sup_img, sup_mask, qry_img)
    assert out["mask"].shape == (64, 64)
    assert out["mask"].dtype == bool
    assert out["prob_map"].shape == (64, 64)
    assert out["abstained"] is False

    m = compute_sample_metrics(out["mask"], qry_mask, pred_score=out["prob_map"])
    assert m["dice"] > 0.85


def test_ablation_abstention_vs_rpgsam_forced_positive() -> None:
    enc = SyntheticFeatureEncoder(img_size=56, patch_size=14, feat_dim=32)
    pred = SyntheticMaskPredictor(sam_image_size=64)

    sup_img, sup_mask = _make_polyp_sample(has_fg=True)
    # Normal frame containing a visually distracting fold/glare region (unlike uniform black)
    neg_img = np.zeros((64, 64, 3), dtype=np.uint8)
    neg_img[:, :] = (20, 40, 180)
    neg_img[20:36, 20:36] = (140, 110, 140)
    neg_mask = np.zeros((64, 64), dtype=np.uint8)

    # Faithful RPG-SAM baseline (bad=0 via use_active_bg_slic=False, min-max + 1/K fallback) forces positive prediction
    rpg_cfg = SAMPolypConfig(
        n_fg_prototypes=4,
        n_bg_prototypes=0,
        p_runs=2,
        use_active_bg_slic=False,
        use_margin_affinity=False,
        use_bg_guided_prompts=False,
        allow_uniform_weight_fallback=True,
        abstention_margin_threshold=None,
    )
    rpg_out = SAMPolypSegmentor(enc, pred, rpg_cfg).predict_one_shot(sup_img, sup_mask, neg_img)
    assert rpg_out["abstained"] is False
    assert rpg_out["mask"].any()  # False positive forced by min-max + fallback

    # SAM-Polyp with active margin gate abstains cleanly on distractor frame
    ours_cfg = SAMPolypConfig(
        n_fg_prototypes=4,
        n_bg_prototypes=4,
        p_runs=2,
        use_active_bg_slic=True,
        use_margin_affinity=True,
        use_bg_guided_prompts=True,
        allow_uniform_weight_fallback=False,
        abstention_margin_threshold=0.50,
    )
    ours_out = SAMPolypSegmentor(enc, pred, ours_cfg).predict_one_shot(sup_img, sup_mask, neg_img)
    assert ours_out["abstained"] is True
    assert not ours_out["mask"].any()
    assert compute_sample_metrics(ours_out["mask"], neg_mask)["frame_fp"] == 0.0
