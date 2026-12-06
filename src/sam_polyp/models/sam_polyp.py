"""SAM-Polyp: Calibrated FG-BG Margin & Active Background-Suppressed 1-Shot Segmentation.

Supports exact configuration toggles to reproduce:
  - Faithful RPG-SAM baseline (`use_active_bg_slic=False`, `use_margin_affinity=False`, `use_bg_guided_prompts=False`)
  - Ablations isolating each individual contribution (`A1`, `A2`, `A3`)
  - Full SAM-Polyp method (`A1 + A2 + A3`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from skimage.segmentation import slic
import torch
import torch.nn.functional as F

from sam_polyp.models.backbones import MaskPredictor, VisualEncoder


@dataclass
class SAMPolypConfig:
    n_fg_prototypes: int = 10
    n_bg_prototypes: int = 10
    slic_compactness: float = 20.0
    slic_sigma: float = 1.0
    p_runs: int = 10
    lamda: float = 1.0
    diffusion_temp: float = 20.0
    weight_gamma: float = 1.0
    q_top_ratio: float = 0.10
    rev_top_ratio: float = 0.10
    thre_low: float = 0.40
    thre_high: float = 0.70
    thre_step: float = 0.05
    area_ref_perc: float = 50.0
    area_alpha: float = 0.30
    cov_thresh: float = 0.90
    iou_thresh: float = 0.80
    max_iter: int = 5
    # Algorithmic ablation switches
    use_active_bg_slic: bool = True
    use_margin_affinity: bool = True
    use_bg_guided_prompts: bool = True
    allow_uniform_weight_fallback: bool = False
    # Validation-calibrated scalar parameters (for use_margin_affinity=True)
    margin_offset: float = 0.05
    margin_scale: float = 8.0
    bg_weight: float = 1.0
    abstention_margin_threshold: float | None = None

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "SAMPolypConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in cfg.items() if k in valid_fields}
        return cls(**filtered)


def extract_slic_prototypes(
    image_np: np.ndarray,
    binary_region_mask: np.ndarray,
    features_norm: torch.Tensor,
    n_segments: int,
    img_size: int,
    patch_size: int,
    compactness: float = 20.0,
    sigma: float = 1.0,
) -> torch.Tensor | None:
    """Pool L2-normalized patch embeddings inside SLIC superpixels restricted to `binary_region_mask`."""
    if n_segments <= 0:
        return None

    img_resized = cv2.resize(image_np, (img_size, img_size), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    msk_resized = cv2.resize(binary_region_mask.astype(np.uint8), (img_size, img_size), interpolation=cv2.INTER_NEAREST) > 0
    if int(msk_resized.sum()) == 0:
        return None

    segments = slic(
        img_resized,
        n_segments=int(n_segments),
        compactness=float(compactness),
        mask=msk_resized,
        start_label=1,
        sigma=float(sigma),
        enforce_connectivity=True,
    )
    feat_h, feat_w = img_size // patch_size, img_size // patch_size
    if features_norm.shape[0] != feat_h * feat_w:
        raise ValueError(f"Expected {feat_h * feat_w} patches, got {features_norm.shape[0]}")

    seg_t = torch.from_numpy(segments).unsqueeze(0).unsqueeze(0).float()
    seg_small = F.interpolate(seg_t, size=(feat_h, feat_w), mode="nearest").squeeze().long()
    seg_flat = seg_small.to(device=features_norm.device).flatten()
    valid = seg_flat > 0
    if int(valid.sum()) == 0:
        return None

    labels, inverse = torch.unique(seg_flat[valid], sorted=True, return_inverse=True)
    feats = features_norm[valid]
    out = torch.zeros((labels.numel(), feats.shape[1]), device=feats.device, dtype=feats.dtype)
    counts = torch.zeros((labels.numel(), 1), device=feats.device, dtype=feats.dtype)
    out.scatter_add_(0, inverse.unsqueeze(1).expand(-1, feats.shape[1]), feats)
    counts.scatter_add_(0, inverse.unsqueeze(1), torch.ones((inverse.numel(), 1), device=feats.device, dtype=feats.dtype))
    protos = out / counts.clamp_min(1.0)
    return F.normalize(protos, p=2, dim=1)


def compute_reliability_weights(
    fg_prototypes: torch.Tensor,
    support_features: torch.Tensor,
    support_fg_flat: torch.Tensor,
    query_features: torch.Tensor,
    q_top_ratio: float,
    rev_top_ratio: float,
    allow_uniform_fallback: bool,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, float]:
    """Compute contrast x reverse-matching purity weights and reverse confidence score."""
    device = support_features.device
    fg_prototypes = fg_prototypes.to(device=device, dtype=support_features.dtype)
    support_fg_flat = support_fg_flat.to(device=device).bool()
    support_bg_flat = ~support_fg_flat

    if support_fg_flat.sum() == 0 or support_bg_flat.sum() == 0:
        contrast = torch.ones(fg_prototypes.shape[0], device=device)
    else:
        sim_sup = support_features @ fg_prototypes.T
        mu_fg = sim_sup[support_fg_flat].mean(dim=0)
        mu_bg = sim_sup[support_bg_flat].mean(dim=0)
        std = sim_sup.std(dim=0, unbiased=False).clamp_min(eps)
        contrast = torch.relu((mu_fg - mu_bg) / std)

    n_query, n_sup = query_features.shape[0], support_features.shape[0]
    top_q = max(1, min(int(n_query * q_top_ratio), n_query))
    top_r = max(1, min(int(n_sup * rev_top_ratio), n_sup))

    sim_q = query_features @ fg_prototypes.T
    idx_q = torch.topk(sim_q, k=top_q, dim=0).indices
    query_mu = query_features[idx_q.reshape(-1)].reshape(top_q, fg_prototypes.shape[0], -1).mean(dim=0)
    query_mu = F.normalize(query_mu, dim=1)

    sim_rev = support_features @ query_mu.T
    idx_r = torch.topk(sim_rev, k=top_r, dim=0).indices
    area_fg = support_fg_flat.float().mean()
    purity = support_fg_flat.float()[idx_r].mean(dim=0)
    reverse = ((purity - area_fg) / (1.0 - area_fg + eps)).clamp(0.0, 1.0)

    raw_weights = (contrast * reverse).clamp_min(0.0)
    reliability_score = float(raw_weights.max().item()) if raw_weights.numel() else 0.0

    if raw_weights.sum() <= eps:
        if allow_uniform_fallback:
            return torch.full_like(raw_weights, 1.0 / max(1, raw_weights.numel())), reliability_score
        return torch.zeros_like(raw_weights), reliability_score

    return raw_weights / raw_weights.sum(), reliability_score


def build_prior_affinity_map(
    fg_prototypes: torch.Tensor,
    bg_prototypes: torch.Tensor | None,
    fg_weights: torch.Tensor,
    query_features: torch.Tensor,
    cfg: SAMPolypConfig,
    img_size: int,
    patch_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None, float]:
    """Generate diffused dense prior map `(1, 1, img_size, img_size)` and optional BG map."""
    hw = query_features.shape[0]
    feat_h, feat_w = img_size // patch_size, img_size // patch_size

    if cfg.use_margin_affinity:
        w = fg_weights.flatten().clamp_min(0.0)
        if w.sum() <= 1e-12:
            empty = torch.zeros((1, 1, img_size, img_size), device=query_features.device)
            return empty, None, -1.0

        w = (w ** cfg.weight_gamma)
        w = w / w.sum().clamp_min(1e-9)
        sim_fg_mat = query_features @ fg_prototypes.T  # (hw, K_fg)
        fg_score = (sim_fg_mat * w.unsqueeze(0)).sum(dim=1)  # weighted cosine similarity

        if bg_prototypes is not None and bg_prototypes.numel() > 0:
            bg_score = (query_features @ bg_prototypes.T).max(dim=1).values
            bg_map = F.interpolate(
                bg_score.view(1, 1, feat_h, feat_w), size=(img_size, img_size), mode="bilinear", align_corners=False
            )
        else:
            bg_score = torch.zeros_like(fg_score)
            bg_map = None

        margin = fg_score - float(cfg.bg_weight) * bg_score
        peak_margin = float(margin.max().item())
        prior = torch.sigmoid((margin - float(cfg.margin_offset)) * float(cfg.margin_scale)).unsqueeze(1)
    else:
        # Faithful RPG-SAM baseline formulation (spatial softmax + optional bg subtraction + min-max)
        w = fg_weights.flatten().clamp_min(0.0)
        if w.sum() <= 1e-12:
            w = torch.ones_like(w)
        if cfg.weight_gamma != 1.0:
            w = (w + 1e-8) ** float(cfg.weight_gamma)
        w = w / (w.sum() + 1e-9) * float(w.numel())

        logits_sum = torch.zeros((hw,), device=query_features.device)
        for i in range(fg_prototypes.shape[0]):
            logits_sum += w[i] * (query_features @ fg_prototypes[i]).flatten()
        prior = torch.softmax(logits_sum, dim=0).unsqueeze(1)

        bg_map = None
        if bg_prototypes is not None and bg_prototypes.numel() > 0:
            bg_acc = torch.zeros((hw,), device=query_features.device)
            for j in range(bg_prototypes.shape[0]):
                sim_bg = torch.softmax((query_features @ bg_prototypes[j]).flatten(), dim=0)
                prior -= float(cfg.lamda) * sim_bg.unsqueeze(1)
                bg_acc = torch.maximum(bg_acc, sim_bg)
            bg_map = F.interpolate(
                bg_acc.view(1, 1, feat_h, feat_w), size=(img_size, img_size), mode="bilinear", align_corners=False
            )

        peak_margin = float((prior.max() - prior.min()).item())
        mn, mx = prior.min(), prior.max()
        prior = (prior - mn) / (mx - mn + 1e-6)

    self_corr = F.softmax((query_features @ query_features.T) * float(cfg.diffusion_temp), dim=1)
    for _ in range(int(cfg.p_runs)):
        prior = self_corr @ prior

    prior = prior.view(1, 1, feat_h, feat_w)
    prior = F.interpolate(prior, size=(img_size, img_size), mode="bilinear", align_corners=False)
    if not cfg.use_margin_affinity:
        mn, mx = prior.min(), prior.max()
        prior = (prior - mn) / (mx - mn + 1e-6)
    return prior, bg_map, peak_margin


def select_geometric_prior_mask(
    prior_map: torch.Tensor,
    cfg: SAMPolypConfig,
    out_size: tuple[int, int],
) -> np.ndarray:
    """Scan thresholds `[thre_low, thre_high]` using solidity x relative-area score."""
    thresholds = torch.arange(cfg.thre_low, cfg.thre_high + 1e-6, cfg.thre_step, device=prior_map.device)
    candidates: list[tuple[float, float, float, np.ndarray]] = []
    areas_for_ref: list[float] = []

    for thre in thresholds:
        binary = F.interpolate((prior_map > thre).float(), size=out_size, mode="nearest").squeeze().cpu().numpy()
        mask_u8 = (binary > 0.5).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        areas = [cv2.contourArea(c) for c in contours]
        max_area = max(areas)
        if max_area <= 0:
            continue
        valid_idx = [i for i, a in enumerate(areas) if a >= 0.2 * max_area]
        total_area, weighted_sol, valid_cnts = 0.0, 0.0, []
        for idx in valid_idx:
            area = float(areas[idx])
            hull_area = float(cv2.contourArea(cv2.convexHull(contours[idx])))
            sol = area / hull_area if hull_area > 0 else 0.0
            weighted_sol += sol * area
            total_area += area
            valid_cnts.append(contours[idx])
        if total_area <= 0:
            continue
        clean = np.zeros_like(mask_u8)
        cv2.drawContours(clean, valid_cnts, -1, 255, thickness=cv2.FILLED)
        candidates.append((float(thre.item()), weighted_sol / total_area, total_area, clean > 0))
        areas_for_ref.append(total_area)

    if not candidates:
        return np.zeros(out_size, dtype=bool)

    area_ref = max(float(np.percentile(areas_for_ref, cfg.area_ref_perc)), 1.0)
    best_score, best_mask = -1.0, candidates[0][3]
    for _, sol, area, cmask in candidates:
        score = sol * (min(1.0, area / (area_ref + 1e-6)) ** float(cfg.area_alpha))
        if score > best_score:
            best_score, best_mask = score, cmask
    return best_mask


def _edt_center(mask_bool: np.ndarray) -> tuple[int, int] | None:
    if not np.any(mask_bool):
        return None
    dist = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 5)
    _, _, _, max_loc = cv2.minMaxLoc(dist)
    return int(max_loc[1]), int(max_loc[0])


def refine_with_sam_prompts(
    query_img_np: np.ndarray,
    predictor: MaskPredictor,
    prior_mask_bool: np.ndarray,
    bg_affinity_map: torch.Tensor | None,
    cfg: SAMPolypConfig,
) -> np.ndarray:
    """Iterative EDT positive + optional BG-guided negative SAM refinement."""
    sam_sz = predictor.sam_image_size
    predictor.set_image(query_img_np)
    prior = cv2.resize(prior_mask_bool.astype(np.uint8), (sam_sz, sam_sz), interpolation=cv2.INTER_NEAREST) > 0
    if not np.any(prior):
        return np.zeros(query_img_np.shape[:2], dtype=bool)

    points_yx: list[tuple[int, int]] = []
    labels: list[int] = []

    # Optional BG-guided initial negative anchor from confident mucosa distractors outside dilated prior
    if cfg.use_bg_guided_prompts and bg_affinity_map is not None:
        dilated = cv2.dilate(prior.astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1) > 0
        bg_resized = F.interpolate(bg_affinity_map, size=(sam_sz, sam_sz), mode="bilinear", align_corners=False)
        bg_np = bg_resized.squeeze().detach().cpu().numpy()
        bg_np[dilated] = -1e9
        if np.max(bg_np) > -1e8:
            by, bx = np.unravel_index(int(np.argmax(bg_np)), bg_np.shape)
            points_yx.append((int(by), int(bx)))
            labels.append(0)

    mask_i = np.zeros((sam_sz, sam_sz), dtype=bool)
    iou_i, cov_i = 0.0, 0.0
    best_iou, best_mask = -1.0, prior

    for _ in range(int(cfg.max_iter)):
        if cov_i < cfg.cov_thresh:
            center = _edt_center((~mask_i) & prior)
            lbl = 1
        else:
            center = _edt_center(mask_i & (~prior))
            lbl = 0
        if center is None:
            break

        points_yx.append(center)
        labels.append(lbl)
        coords_xy = np.asarray(points_yx, dtype=np.float32)[:, ::-1]
        lbl_arr = np.asarray(labels, dtype=np.int32)

        # SAM expects at least one positive point on initial call
        if 1 not in lbl_arr:
            continue

        masks, _, _ = predictor.predict(point_coords=coords_xy, point_labels=lbl_arr, multimask_output=False)
        mask_i = masks[0].astype(bool)
        inter = float(np.logical_and(mask_i, prior).sum())
        union = float(np.logical_or(mask_i, prior).sum())
        prior_sum = float(prior.sum())
        iou_i = inter / union if union > 0 else 0.0
        cov_i = inter / prior_sum if prior_sum > 0 else 0.0
        if iou_i > best_iou:
            best_iou, best_mask = iou_i, mask_i
        if cov_i >= cfg.cov_thresh and iou_i >= cfg.iou_thresh:
            break

    orig_h, orig_w = query_img_np.shape[:2]
    return cv2.resize(best_mask.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0


class SAMPolypSegmentor:
    """Unified 1-shot segmentor cleanly executing both `SAM-Polyp` (Ours) and `RPG-SAM` ablations."""

    def __init__(self, encoder: VisualEncoder, predictor: MaskPredictor, cfg: SAMPolypConfig) -> None:
        self.encoder = encoder
        self.predictor = predictor
        self.cfg = cfg

    @torch.no_grad()
    def predict_one_shot(
        self,
        support_img_np: np.ndarray,
        support_mask_np: np.ndarray,
        query_img_np: np.ndarray,
    ) -> dict[str, Any]:
        sup_feats = self.encoder.extract(support_img_np)
        qry_feats = self.encoder.extract(query_img_np)

        img_size = self.encoder.img_size
        patch_size = self.encoder.patch_size
        feat_h, feat_w = img_size // patch_size, img_size // patch_size

        msk_resized = cv2.resize(support_mask_np.astype(np.uint8), (img_size, img_size), interpolation=cv2.INTER_NEAREST) > 0
        msk_t = torch.from_numpy(msk_resized.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        sup_fg_flat = (F.adaptive_max_pool2d(msk_t, (feat_h, feat_w)).squeeze() > 0.5).flatten().to(sup_feats.device)

        fg_protos = extract_slic_prototypes(
            support_img_np,
            support_mask_np > 0,
            sup_feats,
            n_segments=self.cfg.n_fg_prototypes,
            img_size=img_size,
            patch_size=patch_size,
            compactness=self.cfg.slic_compactness,
            sigma=self.cfg.slic_sigma,
        )
        if fg_protos is None:
            fg_feats = sup_feats[sup_fg_flat]
            fg_protos = F.normalize(fg_feats.mean(dim=0, keepdim=True), p=2, dim=1) if fg_feats.numel() else sup_feats[:1]

        bg_protos: torch.Tensor | None = None
        if self.cfg.use_active_bg_slic and self.cfg.n_bg_prototypes > 0:
            bg_protos = extract_slic_prototypes(
                support_img_np,
                ~(support_mask_np > 0),
                sup_feats,
                n_segments=self.cfg.n_bg_prototypes,
                img_size=img_size,
                patch_size=patch_size,
                compactness=self.cfg.slic_compactness,
                sigma=self.cfg.slic_sigma,
            )

        weights, rel_score = compute_reliability_weights(
            fg_prototypes=fg_protos,
            support_features=sup_feats,
            support_fg_flat=sup_fg_flat,
            query_features=qry_feats,
            q_top_ratio=self.cfg.q_top_ratio,
            rev_top_ratio=self.cfg.rev_top_ratio,
            allow_uniform_fallback=self.cfg.allow_uniform_weight_fallback,
        )

        prior_map, bg_map, peak_margin = build_prior_affinity_map(
            fg_prototypes=fg_protos,
            bg_prototypes=bg_protos,
            fg_weights=weights,
            query_features=qry_feats,
            cfg=self.cfg,
            img_size=img_size,
            patch_size=patch_size,
        )

        if self.cfg.abstention_margin_threshold is not None and peak_margin < self.cfg.abstention_margin_threshold:
            empty_mask = np.zeros(query_img_np.shape[:2], dtype=bool)
            empty_prob = np.zeros(query_img_np.shape[:2], dtype=np.float32)
            return {
                "mask": empty_mask,
                "prob_map": empty_prob,
                "abstained": True,
                "peak_margin": peak_margin,
                "reliability_score": rel_score,
            }

        sam_sz = self.predictor.sam_image_size
        prior_mask = select_geometric_prior_mask(prior_map, self.cfg, out_size=(sam_sz, sam_sz))
        final_mask = refine_with_sam_prompts(query_img_np, self.predictor, prior_mask, bg_map, self.cfg)

        orig_h, orig_w = query_img_np.shape[:2]
        prob_orig = (
            F.interpolate(prior_map, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            .squeeze()
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        return {
            "mask": final_mask,
            "prob_map": prob_orig,
            "abstained": False,
            "peak_margin": peak_margin,
            "reliability_score": rel_score,
        }
