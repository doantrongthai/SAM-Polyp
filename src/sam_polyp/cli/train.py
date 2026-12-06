"""Single entry point for validation-only calibration / hyperparameter selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sam_polyp.cli.factory import build_backbone_pair
from sam_polyp.engine import calibrate_on_validation
from sam_polyp.utils import init_run_directory, load_config, resolve_device, set_global_seed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Calibrate SAM-Polyp hyperparameters strictly on validation splits.")
    parser.add_argument("--config", required=True, help="Experiment YAML config path.")
    parser.add_argument("--data-root", required=True, help="Extracted canonical dataset root.")
    parser.add_argument("--splits-dir", default="splits", help="Directory containing versioned split CSVs.")
    parser.add_argument("--output-dir", default="outputs", help="Root output directory for run artifacts.")
    parser.add_argument("--run-name", default="calibrate_sam_polyp", help="Subdirectory name for this run.")
    parser.add_argument("--device", default="auto", help="Compute device (auto, cpu, cuda:0).")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional cap for fast smoke tests.")
    parser.add_argument("--override", nargs="*", default=[], help="Config dotted key=value overrides.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, overrides=args.override)
    seed_info = set_global_seed(int(cfg.get("seed", 42)), deterministic=bool(cfg.get("deterministic", True)))
    device = resolve_device(args.device)

    run_dir = init_run_directory(
        output_root=args.output_dir,
        run_name=args.run_name,
        cfg=cfg,
        seed_info=seed_info,
        device=device,
        repo_root=Path(__file__).resolve().parents[3],
    )

    enc, pred = build_backbone_pair(cfg, device)
    eval_cfg = cfg.get("evaluation", {})
    val_datasets = list(eval_cfg.get("datasets", ["kvasir", "clinicdb", "colondb", "bkai"]))
    val_seeds = list(eval_cfg.get("val_seeds", [0, 1]))

    best = calibrate_on_validation(
        encoder=enc,
        predictor=pred,
        base_cfg=cfg,
        data_root=args.data_root,
        splits_dir=args.splits_dir,
        val_datasets=val_datasets,
        val_seeds=val_seeds,
        run_dir=run_dir,
        max_val_samples=args.max_val_samples,
        device=device,
    )
    print(json.dumps({"run_dir": str(run_dir), "best_val_params": best}, indent=2))


if __name__ == "__main__":
    main()
