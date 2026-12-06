"""Unit tests for config loading and deterministic seeding."""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import torch

from sam_polyp.utils import load_config, set_global_seed


def test_config_inheritance_and_override(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    child = tmp_path / "child.yaml"
    base.write_text("seed: 42\nmodel:\n  name: sam2\n  tau: 0.9\n", encoding="utf-8")
    child.write_text("base_config: base.yaml\nmodel:\n  tau: 0.85\n", encoding="utf-8")

    cfg = load_config(child, overrides=["seed=7", "model.extra=true"])
    assert cfg["seed"] == 7
    assert cfg["model"]["name"] == "sam2"
    assert cfg["model"]["tau"] == 0.85
    assert cfg["model"]["extra"] is True


def test_deterministic_seeding() -> None:
    set_global_seed(123, deterministic=True)
    r1 = random.random()
    n1 = float(np.random.rand())
    t1 = float(torch.rand(1).item())

    set_global_seed(123, deterministic=True)
    assert random.random() == r1
    assert float(np.random.rand()) == n1
    assert float(torch.rand(1).item()) == t1
