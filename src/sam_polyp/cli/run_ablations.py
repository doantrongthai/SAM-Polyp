"""Single entry point to execute ablation configs cleanly and compare against reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sam_polyp.cli.evaluate import main as evaluate_main
from sam_polyp.engine import aggregate_experiment_comparison


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run all ablation experiments and compute significance tests.")
    parser.add_argument("--configs", nargs="+", required=True, help="Ordered ablation YAML paths.")
    parser.add_argument("--reference", default="a0_rpgsam_baseline", help="Reference run name for Wilcoxon test.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--output-dir", default="outputs/ablations")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true", help="Skip ablations whose seed_summary.csv already exists.")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args(argv)

    run_dirs: dict[str, Path] = {}
    for cfg_path in args.configs:
        name = Path(cfg_path).stem
        out_run = Path(args.output_dir) / name
        if args.skip_existing and (out_run / "seed_summary.csv").exists():
            print(f"Skipping existing ablation run: {out_run}")
            run_dirs[name] = out_run
            continue
        eval_args = [
            "--config",
            cfg_path,
            "--data-root",
            args.data_root,
            "--splits-dir",
            args.splits_dir,
            "--output-dir",
            args.output_dir,
            "--run-name",
            name,
            "--device",
            args.device,
        ]
        if args.max_samples is not None:
            eval_args.extend(["--max-samples", str(args.max_samples)])
        if args.override:
            eval_args.append("--override")
            eval_args.extend(args.override)
        evaluate_main(eval_args)
        run_dirs[name] = out_run

    summary_df, stat_tests = aggregate_experiment_comparison(run_dirs, reference_method=args.reference)
    out_root = Path(args.output_dir)
    summary_df.to_csv(out_root / "ablation_summary.csv", index=False)
    (out_root / "ablation_stat_tests.json").write_text(json.dumps(stat_tests, indent=2), encoding="utf-8")
    print("Saved ablation summary and statistical tests to", out_root)


if __name__ == "__main__":
    main()
