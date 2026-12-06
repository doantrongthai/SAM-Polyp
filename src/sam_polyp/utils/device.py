"""Hardware detection and T4-safe autocast precision handling."""

from __future__ import annotations

from contextlib import nullcontext
from typing import ContextManager

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve compute device cleanly without hardcoding CUDA when unavailable."""
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested ({requested}), but torch.cuda.is_available() is False.")
    return device


def resolve_autocast_dtype(device: torch.device, preference: str = "auto") -> torch.dtype | None:
    """Pick hardware-supported AMP dtype. Turing T4 (sm_75) uses float16, never hardcoded bfloat16."""
    if device.type != "cuda":
        return None
    if preference == "fp32":
        return None
    if preference == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bfloat16 requested, but current CUDA GPU does not support native bfloat16.")
        return torch.bfloat16
    if preference == "fp16":
        return torch.float16
    # auto: prefer bf16 on Ampere+ (sm_80+), otherwise fp16 (e.g., Turing T4 sm_75)
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def safe_autocast(device: torch.device, dtype: torch.dtype | None = None) -> ContextManager:
    """Context manager wrapping torch.autocast safely across CPU, Turing T4 fp16, and Ampere+ bf16."""
    if device.type == "cuda" and dtype is not None:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()
