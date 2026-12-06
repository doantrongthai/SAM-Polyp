"""Factory helpers constructing encoders, SAM backends, and baselines from experiment YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from sam_polyp.models import (
    DINOv2EncoderWrapper,
    SAM1PredictorWrapper,
    SAM2PredictorWrapper,
    SAMPolypConfig,
    SAMPolypSegmentor,
    SyntheticFeatureEncoder,
    SyntheticMaskPredictor,
)
from sam_polyp.models.baselines import (
    GFSAMVendorAdapter,
    MAUPVendorAdapter,
    MatcherVendorAdapter,
    PerSAMStandaloneBaseline,
    ProtoSAMVendorAdapter,
)


def build_sam_predictor(cfg: dict[str, Any], device: torch.device):
    """Instantiate only the configured mask predictor (`sam2`, `sam1`, or `synthetic`)."""
    bcfg = cfg.get("backbone", {})
    mode = bcfg.get("mode", "real")

    if mode == "synthetic":
        return SyntheticMaskPredictor(sam_image_size=int(bcfg.get("sam_image_size", 64)))

    sam_backend = str(bcfg.get("sam_backend", "sam2"))
    if sam_backend == "sam2":
        return SAM2PredictorWrapper(
            config_path=bcfg["sam2_config"],
            checkpoint_path=bcfg["sam2_checkpoint"],
            device=device,
            sam_image_size=int(bcfg.get("sam_image_size", 1024)),
            precision=str(bcfg.get("precision", "auto")),
        )
    if sam_backend == "sam1":
        return SAM1PredictorWrapper(
            model_type=str(bcfg.get("sam1_arch", "vit_h")),
            checkpoint_path=bcfg["sam1_checkpoint"],
            device=device,
            sam_image_size=int(bcfg.get("sam_image_size", 1024)),
            precision=str(bcfg.get("precision", "auto")),
        )
    raise ValueError(f"Unsupported sam_backend: {sam_backend!r}")


def build_backbone_pair(cfg: dict[str, Any], device: torch.device):
    """Instantiate configured visual encoder and mask predictor (`dinov2+sam2|sam1` or `synthetic`)."""
    bcfg = cfg.get("backbone", {})
    mode = bcfg.get("mode", "real")

    if mode == "synthetic":
        enc = SyntheticFeatureEncoder(
            img_size=int(bcfg.get("img_size", 56)),
            patch_size=int(bcfg.get("patch_size", 14)),
            feat_dim=int(bcfg.get("feat_dim", 32)),
            device=device,
        )
        return enc, build_sam_predictor(cfg, device)

    enc = DINOv2EncoderWrapper(
        checkpoint_path=bcfg["dinov2_checkpoint"],
        device=device,
        img_size=int(bcfg.get("img_size", 560)),
        patch_size=int(bcfg.get("patch_size", 14)),
        arch=str(bcfg.get("dinov2_arch", "vit_large")),
        precision=str(bcfg.get("precision", "auto")),
        cache_dir=bcfg.get("feature_cache_dir"),
    )
    return enc, build_sam_predictor(cfg, device)


def build_segmentor_or_baseline(cfg: dict[str, Any], device: torch.device):
    """Build either SAM-Polyp/RPG-SAM segmentor or an unmodified vendor baseline adapter."""
    method_type = str(cfg.get("method_type", "sam_polyp"))
    bcfg = cfg.get("backbone", {})

    if method_type == "sam_polyp":
        enc, pred = build_backbone_pair(cfg, device)
        m_cfg = SAMPolypConfig.from_dict(cfg.get("model", {}))
        return SAMPolypSegmentor(enc, pred, m_cfg), enc, pred

    if method_type == "persam":
        pred = build_sam_predictor(cfg, device)
        return PerSAMStandaloneBaseline(predictor=pred), None, pred

    if method_type == "gfsam":
        model = GFSAMVendorAdapter(
            vendor_dir=bcfg["vendor_dir"],
            dinov2_weights=bcfg["dinov2_checkpoint"],
            sam_weights=bcfg["sam1_checkpoint"],
            device=device,
        )
        return model, None, None

    if method_type == "matcher":
        model = MatcherVendorAdapter(
            vendor_dir=bcfg["vendor_dir"],
            dinov2_weights=bcfg["dinov2_checkpoint"],
            sam_weights=bcfg["sam1_checkpoint"],
            device=device,
            max_sample_iterations=int(cfg.get("model", {}).get("max_sample_iterations", 30)),
        )
        return model, None, None

    if method_type == "protosam":
        model = ProtoSAMVendorAdapter(
            vendor_dir=bcfg["vendor_dir"],
            sam_weights=bcfg["sam1_checkpoint"],
            device=device,
        )
        return model, None, None

    if method_type == "maup":
        model = MAUPVendorAdapter(vendor_dir=bcfg["vendor_dir"], device=device)
        return model, None, None

    raise ValueError(f"Unknown method_type: {method_type!r}")
