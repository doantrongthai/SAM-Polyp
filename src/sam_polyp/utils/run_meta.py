"""Per-run metadata, git state, environment freeze, and artifact directory setup."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import torch


def get_git_state(repo_root: str | Path) -> dict[str, Any]:
    """Capture current git commit SHA and dirty status if inside a git worktree."""
    root = Path(repo_root)
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        commit = "uncommitted-or-empty"

    try:
        status = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(status)
    except Exception:
        dirty = True

    return {"commit": commit, "dirty": dirty}


def capture_hardware_info(device: torch.device) -> dict[str, Any]:
    """Record exact CPU/GPU/CUDA runtime metadata."""
    info: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_total_memory_mb": round(props.total_memory / (1024**2), 2),
                "gpu_compute_capability": f"{props.major}.{props.minor}",
                "cuda_version": torch.version.cuda,
            }
        )
    return info


def init_run_directory(
    output_root: str | Path,
    run_name: str,
    cfg: dict[str, Any],
    seed_info: dict[str, Any],
    device: torch.device,
    repo_root: str | Path = ".",
) -> Path:
    """Create run directory and save config, git commit, environment freeze, hardware, and seed metadata."""
    from sam_polyp.utils.config import save_config

    run_dir = Path(output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "predictions").mkdir(exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)

    save_config(cfg, run_dir / "config.yaml")

    metadata = {
        "git": get_git_state(repo_root),
        "seed": seed_info,
        "hardware": capture_hardware_info(device),
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    try:
        freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True, timeout=15)
    except Exception as exc:  # pragma: no cover
        freeze = f"pip freeze unavailable: {exc}\n"
    (run_dir / "environment_freeze.txt").write_text(freeze, encoding="utf-8")

    return run_dir
