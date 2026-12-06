"""Deterministic seeding and reproducibility diagnostics."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def set_global_seed(seed: int, deterministic: bool = True) -> dict[str, Any]:
    """Set RNG seeds across Python, NumPy, and PyTorch and document determinism state."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    nondeterministic_notes: list[str] = []
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            nondeterministic_notes.append(
                "torch.use_deterministic_algorithms(True, warn_only=True) enabled; "
                "CUDA bilinear/bicubic upsampling and scatter atomicAdd ops may retain minor float nondeterminism."
            )
        except Exception as exc:  # pragma: no cover
            nondeterministic_notes.append(f"Deterministic mode fallback: {exc}")
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        nondeterministic_notes.append("cudnn.benchmark=True (nondeterministic kernels permitted).")

    return {
        "seed": seed,
        "deterministic": deterministic,
        "cuda_available": torch.cuda.is_available(),
        "notes": nondeterministic_notes,
    }


def worker_init_fn(worker_id: int) -> None:
    """Ensure PyTorch DataLoader workers have distinct, deterministic NumPy/Python seeds."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
