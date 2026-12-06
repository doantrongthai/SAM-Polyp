"""Differentiable segmentation losses for unit tests & optional prompt/threshold calibration."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute batch soft Dice loss from raw logits `(B, 1, H, W)` and binary masks `(B, 1, H, W)`."""
    if logits.shape != targets.shape:
        raise ValueError(f"Shape mismatch: logits {tuple(logits.shape)} vs targets {tuple(targets.shape)}")
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, probs.ndim))
    intersection = (probs * targets.float()).sum(dim=dims)
    union = probs.sum(dim=dims) + targets.float().sum(dim=dims)
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


class StructureLoss(nn.Module):
    """Standard PraNet/SAM2-UNet boundary-weighted BCE + soft IoU loss."""

    def __init__(self, boundary_weight: float = 5.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.boundary_weight = float(boundary_weight)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError(f"Shape mismatch: logits {tuple(logits.shape)} vs targets {tuple(targets.shape)}")
        targets_f = targets.float()
        weit = 1.0 + self.boundary_weight * torch.abs(
            F.avg_pool2d(targets_f, kernel_size=31, stride=1, padding=15) - targets_f
        )
        wbce = F.binary_cross_entropy_with_logits(logits, targets_f, reduction="none")
        wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3)).clamp_min(self.eps)

        probs = torch.sigmoid(logits)
        inter = ((probs * targets_f) * weit).sum(dim=(2, 3))
        union = ((probs + targets_f) * weit).sum(dim=(2, 3))
        wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
        return (wbce + wiou).mean()
