"""Baseline adapters wrapping official unmodified vendor repositories under one unified protocol."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Protocol

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from sam_polyp.models.backbones import MaskPredictor


class OneShotBaseline(Protocol):
    def predict_one_shot(
        self,
        support_img_np: np.ndarray,
        support_mask_np: np.ndarray,
        query_img_np: np.ndarray,
    ) -> dict[str, Any]: ...


def _ensure_sys_path(path: Path) -> None:
    s = str(path.resolve())
    if s not in sys.path:
        sys.path.insert(0, s)


class VendorPredictorBridge:
    """Adapts our unified SAM1/SAM2 `MaskPredictor` to match `SamPredictor` interfaces expected by vendor baselines."""

    def __init__(self, predictor: MaskPredictor, encoder_img_size: int = 518) -> None:
        self.predictor = predictor
        self.encoder_img_size = encoder_img_size

        class _Transform:
            def __init__(self, target_length: int) -> None:
                self.target_length = target_length

            def apply_coords(self, coords: np.ndarray, original_size: tuple[int, int]) -> np.ndarray:
                old_h, old_w = original_size
                scale = np.array([self.target_length / max(old_w, 1), self.target_length / max(old_h, 1)])
                return coords * scale

        class _ModelStub:
            mask_threshold = 0.0

        self.transform = _Transform(predictor.sam_image_size)
        self.model = _ModelStub()

    def set_image(self, image_np: np.ndarray) -> None:
        self.predictor.set_image(image_np)

    @property
    def features(self) -> torch.Tensor:
        return torch.empty((1, 256, 64, 64))

    def predict_torch(
        self,
        point_coords: torch.Tensor | None = None,
        point_labels: torch.Tensor | None = None,
        features: torch.Tensor | None = None,
        multimask_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        bs = point_coords.shape[0]
        masks_out, scores_out, logits_out = [], [], []
        for i in range(bs):
            pts = point_coords[i].detach().cpu().numpy()
            lbls = point_labels[i].detach().cpu().numpy()
            m, s, l = self.predictor.predict(point_coords=pts, point_labels=lbls, multimask_output=multimask_output)
            masks_out.append(torch.from_numpy(m).float())
            scores_out.append(torch.from_numpy(s).float())
            logits_out.append(torch.from_numpy(l).float())
        dev = point_coords.device
        return (
            torch.stack(masks_out, dim=0).to(dev),
            torch.stack(scores_out, dim=0).to(dev),
            torch.stack(logits_out, dim=0).to(dev),
            None,
        )


class GFSAMVendorAdapter:
    """Thin zero-edit wrapper around official `ANDYZAQ/GF-SAM` (`matcher/GFSAM.py`)."""

    def __init__(
        self,
        vendor_dir: str | Path,
        dinov2_weights: str | Path,
        sam_weights: str | Path,
        device: torch.device,
        dinov2_size: str = "vit_large",
        sam_size: str = "vit_h",
    ) -> None:
        _ensure_sys_path(Path(vendor_dir))
        from argparse import Namespace
        from matcher.GFSAM import build_model

        args = Namespace(
            dinov2_size=dinov2_size,
            dinov2_weights=str(dinov2_weights),
            sam_size=sam_size,
            sam_weights=str(sam_weights),
            device=device,
        )
        self.device = device
        self.model = build_model(args)

    @torch.no_grad()
    def predict_one_shot(
        self,
        support_img_np: np.ndarray,
        support_mask_np: np.ndarray,
        query_img_np: np.ndarray,
    ) -> dict[str, Any]:
        inp = self.model.input_size
        sup_t = torch.from_numpy(cv2.resize(support_img_np, inp)).permute(2, 0, 1).float().div(255.0)[None, None].to(self.device)
        msk_t = torch.from_numpy((cv2.resize(support_mask_np, inp, interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32))[None, None].to(self.device)
        qry_t = torch.from_numpy(cv2.resize(query_img_np, inp)).permute(2, 0, 1).float().div(255.0)[None].to(self.device)

        self.model.set_reference(sup_t, msk_t)
        self.model.set_target(qry_t)
        pred_masks, _ = self.model.predict()
        self.model.clear()

        pred_np = pred_masks.squeeze().detach().cpu().numpy() > 0
        orig_h, orig_w = query_img_np.shape[:2]
        out_mask = cv2.resize(pred_np.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0
        return {"mask": out_mask, "prob_map": out_mask.astype(np.float32), "abstained": False}


class MatcherVendorAdapter:
    """Thin zero-edit wrapper around official `aim-uofa/Matcher` (`matcher/Matcher.py`)."""

    def __init__(
        self,
        vendor_dir: str | Path,
        dinov2_weights: str | Path,
        sam_weights: str | Path,
        device: torch.device,
        dinov2_size: str = "vit_large",
        sam_size: str = "vit_h",
        max_sample_iterations: int = 30,
    ) -> None:
        # Compatibility shim for legacy NumPy aliases (`np.int`, `np.bool`, `np.float`) inside Matcher repo
        for alias, target in (("int", int), ("bool", bool), ("float", float)):
            if not hasattr(np, alias):
                setattr(np, alias, target)
        _ensure_sys_path(Path(vendor_dir))
        from argparse import Namespace
        from matcher.Matcher import build_matcher_oss

        args = Namespace(
            dinov2_size=dinov2_size,
            dinov2_weights=str(dinov2_weights),
            sam_size=sam_size,
            sam_weights=str(sam_weights),
            points_per_side=32,
            pred_iou_thresh=0.88,
            stability_score_thresh=0.95,
            sel_stability_score_thresh=0.90,
            iou_filter=0.85,
            box_nms_thresh=0.65,
            output_layer=3,
            dense_multimask_output=0,
            use_dense_mask=1,
            multimask_output=1,
            emd_filter=0.0,
            purity_filter=0.02,
            coverage_filter=0.0,
            use_score_filter=True,
            deep_score_filter=0.33,
            deep_score_norm_filter=0.1,
            topk_scores_threshold=0.0,
            num_centers=8,
            use_box=False,
            use_points_or_centers=True,
            sample_range=(4, 6),
            max_sample_iterations=max_sample_iterations,
            alpha=1.0,
            beta=0.0,
            exp=0.0,
            num_merging_mask=9,
            device=device,
        )
        self.device = device
        self.model = build_matcher_oss(args)

    @torch.no_grad()
    def predict_one_shot(
        self,
        support_img_np: np.ndarray,
        support_mask_np: np.ndarray,
        query_img_np: np.ndarray,
    ) -> dict[str, Any]:
        inp = self.model.input_size
        sup_t = torch.from_numpy(cv2.resize(support_img_np, inp)).permute(2, 0, 1).float().div(255.0)[None, None].to(self.device)
        msk_t = torch.from_numpy((cv2.resize(support_mask_np, inp, interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32))[None, None].to(self.device)
        qry_t = torch.from_numpy(cv2.resize(query_img_np, inp)).permute(2, 0, 1).float().div(255.0)[None].to(self.device)

        self.model.set_reference(sup_t, msk_t)
        self.model.set_target(qry_t)
        pred_masks = self.model.predict()
        self.model.clear()

        pred_np = pred_masks.squeeze().detach().cpu().numpy() > 0
        orig_h, orig_w = query_img_np.shape[:2]
        out_mask = cv2.resize(pred_np.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0
        return {"mask": out_mask, "prob_map": out_mask.astype(np.float32), "abstained": False}


class PerSAMStandaloneBaseline:
    """Faithful PerSAM cosine-prior + top-1 pos/neg SAM prompt baseline using any MaskPredictor."""

    def __init__(self, predictor: MaskPredictor, sam1_predictor_for_feats: Any | None = None) -> None:
        self.predictor = predictor
        self.sam1 = sam1_predictor_for_feats  # official PerSAM extracts cosine map in SAM image encoder space

    @torch.no_grad()
    def predict_one_shot(
        self,
        support_img_np: np.ndarray,
        support_mask_np: np.ndarray,
        query_img_np: np.ndarray,
    ) -> dict[str, Any]:
        # Support SAM feature extraction when SAM1 predictor is exposed, else fallback cleanly on predictor
        src_pred = self.sam1.predictor if self.sam1 is not None else self.predictor.predictor
        sup_rgb = cv2.resize(support_img_np, (1024, 1024))
        sup_msk = (cv2.resize(support_mask_np.astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        src_pred.set_image(sup_rgb)
        ref_feat = src_pred.get_image_embedding().squeeze(0).float()  # (C, 64, 64)
        fh, fw = ref_feat.shape[-2:]
        msk_small = (
            F.interpolate(torch.from_numpy(sup_msk).float()[None, None], size=(fh, fw), mode="bilinear")[0, 0] > 0.5
        ).to(ref_feat.device)
        if int(msk_small.sum()) == 0:
            msk_small[fh // 2, fw // 2] = True
        fg_vec = F.normalize(ref_feat.permute(1, 2, 0)[msk_small].mean(dim=0, keepdim=True), p=2, dim=1)

        if self.sam1 is None:
            # Query feature embedding is already cached on self.predictor after set_image(query_img_np)
            self.predictor.set_image(query_img_np)
        else:
            qry_rgb = cv2.resize(query_img_np, (1024, 1024))
            src_pred.set_image(qry_rgb)
        qry_feat = src_pred.get_image_embedding().squeeze(0).float()
        qry_flat = F.normalize(qry_feat.permute(1, 2, 0).reshape(-1, fg_vec.shape[1]), p=2, dim=1)
        sim = (qry_flat @ fg_vec.T).reshape(fh, fw)
        sim_up = F.interpolate(sim[None, None], size=(self.predictor.sam_image_size, self.predictor.sam_image_size), mode="bilinear")[0, 0]

        pos_idx = torch.argmax(sim_up)
        neg_idx = torch.argmin(sim_up)
        py, px = int(pos_idx // sim_up.shape[1]), int(pos_idx % sim_up.shape[1])
        ny, nx = int(neg_idx // sim_up.shape[1]), int(neg_idx % sim_up.shape[1])

        if self.sam1 is not None:
            self.predictor.set_image(query_img_np)
        masks, _, _ = self.predictor.predict(
            point_coords=np.array([[px, py], [nx, ny]], dtype=np.float32),
            point_labels=np.array([1, 0], dtype=np.int32),
            multimask_output=False,
        )
        orig_h, orig_w = query_img_np.shape[:2]
        out_mask = cv2.resize(masks[0].astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0
        prob = cv2.resize(torch.sigmoid(sim_up).cpu().numpy().astype(np.float32), (orig_w, orig_h))
        return {"mask": out_mask, "prob_map": prob, "abstained": False}


class MAUPVendorAdapter:
    """Thin zero-edit wrapper around official `YazhouZhu19/MAUP` (`models/fewshot.py`)."""

    def __init__(self, vendor_dir: str | Path, device: torch.device) -> None:
        # Expects cwd (or symlinks) holding `./checkpoints/sam_vit_h_4b8939.pth` and `./dinov2_weights`
        _ensure_sys_path(Path(vendor_dir))
        from models.fewshot import FewShotSeg

        self.device = device
        self.model = FewShotSeg().to(device).eval()

    @torch.no_grad()
    def predict_one_shot(
        self,
        support_img_np: np.ndarray,
        support_mask_np: np.ndarray,
        query_img_np: np.ndarray,
    ) -> dict[str, Any]:
        # HuggingFace facebook/dinov2-large expects native 518x518 when interpolate_pos_encoding is not passed
        sup_t = torch.from_numpy(cv2.resize(support_img_np, (518, 518))).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        msk_t = torch.from_numpy((cv2.resize(support_mask_np, (518, 518), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)).unsqueeze(0).to(self.device)
        qry_t = torch.from_numpy(cv2.resize(query_img_np, (518, 518))).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        dummy_qmask = torch.zeros_like(msk_t)
        pred_probs = self.model([[sup_t]], [[msk_t]], [qry_t], dummy_qmask)
        # MAUP fewshot.py returns [1-mask, mask] probability channels in [0, 1], not logits
        pred_prob = pred_probs[0, 1].detach().cpu().numpy()
        orig_h, orig_w = query_img_np.shape[:2]
        out_prob = cv2.resize(pred_prob.astype(np.float32), (orig_w, orig_h))
        return {"mask": out_prob > 0.5, "prob_map": out_prob, "abstained": False}


class ProtoSAMVendorAdapter:
    """Thin wrapper around official `levayz/ProtoSAM` (`dinov2_l14` training-free mode)."""

    def __init__(self, vendor_dir: str | Path, sam_weights: str | Path, device: torch.device) -> None:
        _ensure_sys_path(Path(vendor_dir))
        from models.ProtoSAM import ALPNetWrapper, InputFactory, ProtoSAM, TYPE_ALPNET
        from models.grid_proto_fewshot import FewShotSeg

        self.device = device
        self.InputFactory = InputFactory
        self.TYPE_ALPNET = TYPE_ALPNET
        protosam_cfg = {
            "align": True,
            "dinov2_loss": False,
            "use_coco_init": False,
            "which_model": "dinov2_l14",
            "cls_name": "grid_proto",
            "proto_grid_size": 8,
            "feature_hw": [48, 48],
            "reload_model_path": None,
            "lora": 0,
            "use_slice_adapter": False,
            "adapter_layers": 3,
            "debug": False,
            "use_pos_enc": False,
        }
        alpnet = FewShotSeg(672, None, protosam_cfg).to(device).eval()
        wrapped_alpnet = ALPNetWrapper(alpnet)
        self.model = ProtoSAM(
            image_size=(1024, 1024),
            coarse_segmentation_model=wrapped_alpnet,
            sam_pretrained_path=str(sam_weights),
            use_points=True,
            use_bbox=True,
            use_cca=True,
        ).to(device).eval()

    @torch.no_grad()
    def predict_one_shot(
        self,
        support_img_np: np.ndarray,
        support_mask_np: np.ndarray,
        query_img_np: np.ndarray,
    ) -> dict[str, Any]:
        sup_t = torch.from_numpy(cv2.resize(support_img_np, (672, 672))).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        msk_t = torch.from_numpy((cv2.resize(support_mask_np, (672, 672), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)).unsqueeze(0).to(self.device)
        qry_t = torch.from_numpy(cv2.resize(query_img_np, (672, 672))).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        inp = self.InputFactory.create_input(
            self.TYPE_ALPNET,
            qry_t,
            support_images=[sup_t],
            support_labels=[msk_t],
            isval=True,
            val_wsize=None,
        )
        pred_2d, _ = self.model(qry_t, inp)
        pred_np = pred_2d.detach().cpu().numpy() > 0
        orig_h, orig_w = query_img_np.shape[:2]
        out_mask = cv2.resize(pred_np.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0
        return {"mask": out_mask, "prob_map": out_mask.astype(np.float32), "abstained": False}
