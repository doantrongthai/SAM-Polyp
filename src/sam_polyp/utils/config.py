"""YAML configuration loading and deep merging utilities."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = deepcopy(val)
    return merged


def _parse_override_value(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def load_config(config_path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML experiment config supporting optional `base_config` inheritance and CLI `k=v` overrides."""
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh) or {}

    base_rel = raw_cfg.pop("base_config", None)
    if base_rel is not None:
        base_cfg = load_config((path.parent / base_rel).resolve())
        cfg = _deep_merge(base_cfg, raw_cfg)
    else:
        cfg = raw_cfg

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Config override must use key=value syntax, got: {item!r}")
        dotted_key, raw_val = item.split("=", 1)
        keys = dotted_key.strip().split(".")
        cursor = cfg
        for k in keys[:-1]:
            if k not in cursor or not isinstance(cursor[k], dict):
                cursor[k] = {}
            cursor = cursor[k]
        cursor[keys[-1]] = _parse_override_value(raw_val.strip())

    cfg["_meta"] = {"config_path": str(path)}
    return cfg


def save_config(cfg: dict[str, Any], out_path: str | Path) -> None:
    """Persist resolved experiment configuration as YAML."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
