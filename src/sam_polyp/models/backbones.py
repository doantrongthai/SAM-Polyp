"""Unified visual encoders (DINOv2), SAM1/SAM2 predictor backends, and CPU test doubles."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from typing import Protocol

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from sam_polyp.utils.device import resolve_autocast_dtype, safe_autocast


class VisualEncoder(Protocol):
    img_size: int
    patch_size: int

    def extract(self, image_np: np.ndarray) -> torch.Tensor:
        """Return L2-normalized patch embeddings of shape `(H_p * W_p, D)`."""


class MaskPredictor(Protocol):
    sam_image_size: int

    def set_image(self, image_np: np.ndarray) -> None: ...

    def predict(
        self,
        point_coords: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        box: np.ndarray | None = None,
        multimask_output: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


def interpolate_pos_embed(model: nn.Module, checkpoint_pos_embed: torch.Tensor) -> torch.Tensor:
    """Bicubic-interpolate DINOv2 positional embeddings to target patch grid."""
    cls_pos = checkpoint_pos_embed[:, :1, :]
    patch_pos = checkpoint_pos_embed[:, 1:, :]
    dim = patch_pos.shape[-1]

    old_grid = int(patch_pos.shape[1] ** 0.5)
    patch_pos = patch_pos.reshape(1, old_grid, old_grid, dim).permute(0, 3, 1, 2)

    new_grid = int(model.patch_embed.num_patches ** 0.5)
    patch_pos = F.interpolate(patch_pos, size=(new_grid, new_grid), mode="bicubic", align_corners=False)
    patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, dim)
    return torch.cat([cls_pos, patch_pos], dim=1)


def preprocess_encoder_tensor(image_np: np.ndarray, img_size: int) -> torch.Tensor:
    """Deterministic RGB preprocessing matching DINOv2 eval pipeline (`Resize -> CenterCrop`)."""
    h, w = image_np.shape[:2]
    scale = img_size / min(h, w) if min(h, w) > 0 else 1.0
    # Resize shortest side or exact square consistently with square polyp images
    resized = cv2.resize(image_np, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
    return tensor


class DINOv2EncoderWrapper:
    """Official Meta DINOv2 encoder wrapper with optional disk caching and Turing-safe fp16 autocast."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: torch.device,
        img_size: int = 560,
        patch_size: int = 14,
        arch: str = "vit_large",
        precision: str = "auto",
        cache_dir: str | Path | None = None,
    ) -> None:
        vendor_dino = Path(__file__).resolve().parents[3] / "vendor" / "dinov2"
        if vendor_dino.exists() and str(vendor_dino) not in sys.path:
            sys.path.insert(0, str(vendor_dino))
        from dinov2.models import vision_transformer as vits

        self.device = device
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.amp_dtype = resolve_autocast_dtype(device, precision)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        if arch == "vit_large":
            model = vits.vit_large(patch_size=self.patch_size, img_size=self.img_size, block_chunks=0, init_values=1.0)
        elif arch == "vit_base":
            model = vits.vit_base(patch_size=self.patch_size, img_size=self.img_size, block_chunks=0, init_values=1.0)
        else:
            raise ValueError(f"Unsupported DINOv2 arch: {arch}")

        state_dict = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        if isinstance(state_dict, dict) and "model" in state_dict and isinstance(state_dict["model"], dict):
            state_dict = state_dict["model"]
        if "pos_embed" in state_dict:
            state_dict["pos_embed"] = interpolate_pos_embed(model, state_dict["pos_embed"])
        model.load_state_dict(state_dict, strict=False)
        self.model = model.eval().to(device)

    @torch.no_grad()
    def extract(self, image_np: np.ndarray) -> torch.Tensor:
        cache_file: Path | None = None
        if self.cache_dir is not None:
            key = hashlib.md5(image_np.tobytes()).hexdigest() + f"_{self.img_size}_{self.patch_size}"
            cache_file = self.cache_dir / f"{key}.pt"
            if cache_file.exists():
                return torch.load(cache_file, map_location=self.device, weights_only=True).float()

        x = preprocess_encoder_tensor(image_np, self.img_size)
        x = self.normalize(x).unsqueeze(0).to(self.device)
        with safe_autocast(self.device, self.amp_dtype):
            feats = self.model.get_intermediate_layers(x, n=1)[0].squeeze(0)
        feats_norm = F.normalize(feats.float(), p=2, dim=1)

        if cache_file is not None:
            torch.save(feats_norm.half().cpu(), cache_file)
        return feats_norm


class SAM2PredictorWrapper:
    """Wrapper around `SAM2ImagePredictor` enforcing Turing-safe autocast and explicit sizing."""

    def __init__(
        self,
        config_path: str | Path,
        checkpoint_path: str | Path,
        device: torch.device,
        sam_image_size: int = 1024,
        precision: str = "auto",
    ) -> None:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.device = device
        self.sam_image_size = int(sam_image_size)
        self.amp_dtype = resolve_autocast_dtype(device, precision)
        model = build_sam2(config_file=str(config_path), ckpt_path=str(checkpoint_path), device=device)
        self.predictor = SAM2ImagePredictor(model)

    def set_image(self, image_np: np.ndarray) -> None:
        resized = cv2.resize(image_np, (self.sam_image_size, self.sam_image_size), interpolation=cv2.INTER_CUBIC)
        with torch.no_grad(), safe_autocast(self.device, self.amp_dtype):
            self.predictor.set_image(resized)

    def predict(
        self,
        point_coords: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        box: np.ndarray | None = None,
        multimask_output: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with torch.no_grad(), safe_autocast(self.device, self.amp_dtype):
            return self.predictor.predict(
                point_coords=None if point_coords is None else point_coords.copy(),
                point_labels=None if point_labels is None else point_labels.copy(),
                box=None if box is None else box.copy(),
                multimask_output=multimask_output,
            )


class SAM1PredictorWrapper:
    """Wrapper around official `segment_anything.SamPredictor` for fair SAM1-vs-SAM2 comparison."""

    def __init__(
        self,
        model_type: str,
        checkpoint_path: str | Path,
        device: torch.device,
        sam_image_size: int = 1024,
        precision: str = "auto",
    ) -> None:
        from segment_anything import SamPredictor, sam_model_registry

        self.device = device
        self.sam_image_size = int(sam_image_size)
        self.amp_dtype = resolve_autocast_dtype(device, precision)
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path)).to(device).eval()
        self.predictor = SamPredictor(sam)

    def set_image(self, image_np: np.ndarray) -> None:
        resized = cv2.resize(image_np, (self.sam_image_size, self.sam_image_size), interpolation=cv2.INTER_CUBIC)
        with torch.no_grad(), safe_autocast(self.device, self.amp_dtype):
            self.predictor.set_image(resized)

    def predict(
        self,
        point_coords: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        box: np.ndarray | None = None,
        multimask_output: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with torch.no_grad(), safe_autocast(self.device, self.amp_dtype):
            return self.predictor.predict(
                point_coords=None if point_coords is None else point_coords.copy(),
                point_labels=None if point_labels is None else point_labels.copy(),
                box=None if box is None else box.copy(),
                multimask_output=multimask_output,
            )


class SyntheticFeatureEncoder:
    """Deterministic CPU encoder double mapping RGB patch statistics into normalized feature space."""

    def __init__(self, img_size: int = 56, patch_size: int = 14, feat_dim: int = 32, device: torch.device | None = None) -> None:
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.feat_dim = int(feat_dim)
        self.device = device or torch.device("cpu")
        g = torch.Generator().manual_seed(0)
        self.proj = torch.randn(3 * patch_size * patch_size, feat_dim, generator=g)

    @torch.no_grad()
    def extract(self, image_np: np.ndarray) -> torch.Tensor:
        x = preprocess_encoder_tensor(image_np, self.img_size)  # (3, H, W)
        p = self.patch_size
        gh, gw = self.img_size // p, self.img_size // p
        patches = x.unfold(1, p, p).unfold(2, p, p)  # (3, gh, gw, p, p)
        patches = patches.permute(1, 2, 0, 3, 4).reshape(gh * gw, -1)
        mean_rgb = x.unfold(1, p, p).unfold(2, p, p).mean(dim=(3, 4)).permute(1, 2, 0).reshape(gh * gw, 3)
        proj_norm = F.normalize(patches @ self.proj, p=2, dim=1)
        # Center RGB around 0.5 so distinct foreground vs background colors span orthogonal directions
        centered_rgb = (mean_rgb - 0.5) * 2.0
        raw = torch.cat([centered_rgb * 4.0, proj_norm[:, 3:] * 0.25], dim=1)
        return F.normalize(raw.to(self.device), p=2, dim=1)


class SyntheticMaskPredictor:
    """Deterministic CPU predictor returning local color-consistent flood blobs around prompt coordinates."""

    def __init__(self, sam_image_size: int = 64) -> None:
        self.sam_image_size = int(sam_image_size)
        self._image_np: np.ndarray | None = None

    def set_image(self, image_np: np.ndarray) -> None:
        self._image_np = cv2.resize(image_np, (self.sam_image_size, self.sam_image_size), interpolation=cv2.INTER_NEAREST)

    def predict(
        self,
        point_coords: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        box: np.ndarray | None = None,
        multimask_output: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._image_np is not None, "Call set_image before predict."
        h, w = self.sam_image_size, self.sam_image_size
        mask = np.zeros((h, w), dtype=bool)
        if point_coords is not None and point_labels is not None:
            pos_pts = [pt for pt, lbl in zip(point_coords, point_labels) if int(lbl) == 1]
            if pos_pts:
                px, py = int(np.clip(pos_pts[0][0], 0, w - 1)), int(np.clip(pos_pts[0][1], 0, h - 1))
                seed_rgb = self._image_np[py, px].astype(np.float32)
                dist = np.linalg.norm(self._image_np.astype(np.float32) - seed_rgb[None, None, :], axis=-1)
                mask = dist < 40.0
                for npt, lbl in zip(point_coords, point_labels):
                    if int(lbl) == 0:
                        yy, xx = np.ogrid[:h, :w]
                        rad2 = (xx - npt[0]) ** 2 + (yy - npt[1]) ** 2
                        mask[rad2 <= max(4, (h // 10) ** 2)] = False
        logits = np.where(mask, 2.0, -2.0).astype(np.float32)[None, :, :]
        return mask[None, :, :], np.array([0.9], dtype=np.float32), logits
