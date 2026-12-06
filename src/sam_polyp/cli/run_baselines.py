"""Single entry point to run a suite of baseline configs under identical protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

from sam_polyp.cli.evaluate import main as evaluate_main


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Execute multiple baseline configs sequentially.")
    parser.add_argument("--configs", nargs="+", required=True, help="List of baseline YAML configs.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--output-dir", default="outputs/baselines")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args(argv)

    for cfg_path in args.configs:
        name = Path(cfg_path).stem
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


if __name__ == "__main__":
    main()
