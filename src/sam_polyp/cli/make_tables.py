"""Automatically generate Markdown and LaTeX tables directly from raw run logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from sam_polyp.engine import aggregate_experiment_comparison


def _format_cell(mean_val: float, std_val: float) -> str:
    return f"{mean_val * 100:.2f} +/- {std_val * 100:.2f}"


def _format_tex_cell(mean_val: float, std_val: float) -> str:
    return f"{mean_val * 100:.2f} $\\pm$ {std_val * 100:.2f}"


def generate_tables_from_runs(
    run_dirs: dict[str, Path],
    reference_method: str,
    out_dir: str | Path,
    table_name: str = "table_main",
) -> dict[str, str]:
    """Read raw logs in `run_dirs`, compute stats, and write CSV, Markdown, and LaTeX tables."""
    summary_df, stat_tests = aggregate_experiment_comparison(run_dirs, reference_method=reference_method)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / f"{table_name}.csv"
    summary_df.to_csv(csv_path, index=False)

    stat_path = out / f"{table_name}_wilcoxon.json"
    stat_path.write_text(json.dumps(stat_tests, indent=2), encoding="utf-8")

    datasets = sorted(summary_df["dataset"].unique())
    methods = list(run_dirs.keys())

    # Markdown Table
    md_lines = [
        "| Method | " + " | ".join(f"{ds} (Dice / IoU %)" for ds in datasets) + " |",
        "|---|" + "|".join("---" for _ in datasets) + "|",
    ]
    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\begin{tabular}{l" + "c" * len(datasets) + "}",
        "\\toprule",
        "Method & " + " & ".join(datasets) + " \\\\",
        "\\midrule",
    ]

    for m in methods:
        sub = summary_df[summary_df["method"] == m].set_index("dataset")
        md_cells, tex_cells = [], []
        for ds in datasets:
            if ds in sub.index:
                r = sub.loc[ds]
                md_cells.append(f"{_format_cell(r['dice_mean'], r['dice_std'])} / {_format_cell(r['iou_mean'], r['iou_std'])}")
                tex_cells.append(_format_tex_cell(r["dice_mean"], r["dice_std"]))
            else:
                md_cells.append("--")
                tex_cells.append("--")
        md_lines.append(f"| {m} | " + " | ".join(md_cells) + " |")
        tex_lines.append(f"{m.replace('_', '\\_')} & " + " & ".join(tex_cells) + " \\\\")

    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])

    md_path = out / f"{table_name}.md"
    tex_path = out / f"{table_name}.tex"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    outputs = {"csv": str(csv_path), "md": str(md_path), "tex": str(tex_path), "stats": str(stat_path)}
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(datasets)), 4.2))
        x = np.arange(len(datasets))
        width = 0.8 / max(1, len(methods))
        for idx, m in enumerate(methods):
            sub = summary_df[summary_df["method"] == m].set_index("dataset")
            means = [float(sub.loc[ds, "dice_mean"]) * 100.0 if ds in sub.index else 0.0 for ds in datasets]
            stds = [float(sub.loc[ds, "dice_std"]) * 100.0 if ds in sub.index else 0.0 for ds in datasets]
            ax.bar(x + idx * width, means, width, yerr=stds, capsize=3, label=m)
        ax.set_xticks(x + width * (len(methods) - 1) / 2.0)
        ax.set_xticklabels(datasets)
        ax.set_ylabel("mDice (%)")
        ax.set_title("Polyp Segmentation Comparison (Mean +/- Std across Seeds)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        png_path = out / f"{table_name}_fig.png"
        pdf_path = out / f"{table_name}_fig.pdf"
        fig.savefig(png_path, dpi=200)
        fig.savefig(pdf_path)
        plt.close(fig)
        outputs["fig_png"] = str(png_path)
        outputs["fig_pdf"] = str(pdf_path)
    except ImportError:
        pass

    return outputs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build tables automatically from raw evaluation run directories.")
    parser.add_argument("--runs-root", required=True, help="Directory containing `<method>/seed_summary.csv` & `per_sample.csv`.")
    parser.add_argument("--methods", nargs="*", default=None, help="Optional explicit ordered list of run subdirs.")
    parser.add_argument("--reference", default="a0_rpgsam_baseline", help="Reference method for paired Wilcoxon test.")
    parser.add_argument("--out-dir", default="outputs/tables")
    parser.add_argument("--table-name", default="table_main")
    args = parser.parse_args(argv)

    root = Path(args.runs_root)
    sub_names = args.methods or sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "seed_summary.csv").exists())
    run_dirs = {name: root / name for name in sub_names}
    if not run_dirs:
        raise ValueError(f"No valid evaluation run directories found inside {root}")

    written = generate_tables_from_runs(run_dirs, reference_method=args.reference, out_dir=args.out_dir, table_name=args.table_name)
    print(json.dumps(written, indent=2))


if __name__ == "__main__":
    main()
