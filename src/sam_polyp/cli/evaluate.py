"""Single entry point for multi-seed evaluation on untouched test splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from sam_polyp.cli.factory import build_segmentor_or_baseline
from sam_polyp.engine import evaluate_method_on_dataset
from sam_polyp.metrics import summarize_across_seeds
from sam_polyp.utils import init_run_directory, load_config, resolve_device, set_global_seed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate SAM-Polyp or baseline across multiple support seeds.")
    parser.add_argument("--config", required=True, help="Experiment YAML config path.")
    parser.add_argument("--data-root", required=True, help="Extracted canonical dataset root.")
    parser.add_argument("--splits-dir", default="splits", help="Directory containing versioned split CSVs.")
    parser.add_argument("--checkpoint", default=None, help="Optional calibrated_params.json from train/calibration.")
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Split to evaluate.")
    parser.add_argument("--output-dir", default="outputs", help="Root output directory.")
    parser.add_argument("--run-name", required=True, help="Subdirectory name for this evaluation run.")
    parser.add_argument("--device", default="auto", help="Compute device.")
    parser.add_argument("--save-masks", action="store_true", help="Save per-sample predicted binary masks.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional sample limit per dataset/seed.")
    parser.add_argument("--override", nargs="*", default=[], help="Config dotted key=value overrides.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, overrides=args.override)
    if args.checkpoint:
        cal = json.loads(Path(args.checkpoint).read_text(encoding="utf-8"))
        cfg.setdefault("model", {}).update({k: v for k, v in cal.items() if k != "val_mean_dice"})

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

    model, _, _ = build_segmentor_or_baseline(cfg, device)
    eval_cfg = cfg.get("evaluation", {})
    datasets = list(eval_cfg.get("datasets", ["kvasir", "clinicdb", "colondb", "bkai"]))
    seeds = list(eval_cfg.get("seeds", [0, 1, 2, 3, 4]))

    all_samples, all_seeds = [], []
    for ds_name in datasets:
        s_df, k_df = evaluate_method_on_dataset(
            predict_fn=model.predict_one_shot,
            data_root=args.data_root,
            splits_dir=args.splits_dir,
            dataset_name=ds_name,
            split=args.split,
            seeds=seeds,
            run_dir=run_dir,
            save_pred_masks=args.save_masks,
            max_samples=args.max_samples,
            device=device,
        )
        all_samples.append(s_df)
        all_seeds.append(k_df)

    sample_cat = pd.concat(all_samples, ignore_index=True)
    seed_cat = pd.concat(all_seeds, ignore_index=True)
    sample_cat.to_csv(run_dir / "per_sample.csv", index=False)
    seed_cat.to_csv(run_dir / "seed_summary.csv", index=False)

    agg = {}
    for ds_name, grp in seed_cat.groupby("dataset", sort=True):
        agg[str(ds_name)] = {
            "dice": summarize_across_seeds(grp["mean_dice"].tolist()),
            "iou": summarize_across_seeds(grp["mean_iou"].tolist()),
        }
    (run_dir / "metrics_aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "aggregate": agg}, indent=2))


if __name__ == "__main__":
    main()
