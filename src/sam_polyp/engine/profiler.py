"""Efficiency profiling: parameter counts, MACs/FLOPs, warmup-guarded latency, and peak VRAM."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn


def count_parameters(module: nn.Module) -> dict[str, int]:
    """Count total and trainable parameters of any PyTorch nn.Module."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def measure_flops_and_macs(module: nn.Module, sample_input: torch.Tensor) -> dict[str, Any]:
    """Measure forward FLOPs/MACs using PyTorch FlopCounterMode when available."""
    module.eval()
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = module(sample_input)
        total_flops = int(fc.get_total_flops())
        return {
            "flops": total_flops,
            "macs_approx": int(total_flops // 2),
            "gflops": round(total_flops / 1e9, 4),
            "protocol": f"FlopCounterMode on input shape {tuple(sample_input.shape)}",
        }
    except Exception as exc:  # pragma: no cover
        return {
            "flops": None,
            "macs_approx": None,
            "gflops": None,
            "protocol": f"FlopCounterMode unavailable: {exc}",
        }


def benchmark_latency_and_memory(
    fn,
    device: torch.device,
    warmup: int = 3,
    runs: int = 10,
) -> dict[str, Any]:
    """Measure synchronized latency (`mean +- std` ms/sample) and peak CUDA memory."""
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    timings_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if device.type == "cuda"
        else 0.0
    )
    t_tensor = torch.tensor(timings_ms, dtype=torch.float64)
    return {
        "warmup": warmup,
        "runs": runs,
        "latency_ms_mean": float(t_tensor.mean().item()),
        "latency_ms_std": float(t_tensor.std(unbiased=True).item()) if runs > 1 else 0.0,
        "peak_vram_mb": peak_mb,
        "device": str(device),
    }
