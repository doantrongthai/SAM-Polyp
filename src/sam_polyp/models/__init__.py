"""Models, unified encoder/SAM backends, losses, and baseline adapters."""

from sam_polyp.models.backbones import (
    DINOv2EncoderWrapper,
    MaskPredictor,
    SAM1PredictorWrapper,
    SAM2PredictorWrapper,
    SyntheticFeatureEncoder,
    SyntheticMaskPredictor,
    VisualEncoder,
)
from sam_polyp.models.losses import StructureLoss, soft_dice_loss
from sam_polyp.models.sam_polyp import SAMPolypConfig, SAMPolypSegmentor

__all__ = [
    "DINOv2EncoderWrapper",
    "MaskPredictor",
    "SAM1PredictorWrapper",
    "SAM2PredictorWrapper",
    "SAMPolypConfig",
    "SAMPolypSegmentor",
    "StructureLoss",
    "SyntheticFeatureEncoder",
    "SyntheticMaskPredictor",
    "VisualEncoder",
    "soft_dice_loss",
]
