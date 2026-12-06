"""End-to-end CPU smoke test validating calibration, 3-seed evaluation, ablations, profiling, and tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn

from sam_polyp.cli.evaluate import main as evaluate_main
from sam_polyp.cli.make_tables import main as tables_main
from sam_polyp.cli.profile_efficiency import main as profile_main
from sam_polyp.cli.run_ablations import main as ablations_main
from sam_polyp.cli.train import main as train_main
from sam_polyp.engine import count_parameters, measure_flops_and_macs


def _create_mini_polyp_dataset(root: Path, splits_dir: Path, ds_name: str = "mini_ds") -> None:
    ds_dir = root / ds_name
    (ds_dir / "images").mkdir(parents=True, exist_ok=True)
    (ds_dir / "masks").mkdir(parents=True, exist_ok=True)

    rows = []
    # 3 val support samples + 2 val query + 3 test samples
    for idx in range(8):
        cid = f"s{idx:02d}"
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[:, :] = (20, 40, 180)
        img[4:18, 4:18] = (140, 110, 140)  # distractor glare/fold
        img[22:46, 22:46] = (220, 50, 50)  # polyp foreground
        msk = np.zeros((64, 64), dtype=np.uint8)
        msk[22:46, 22:46] = 255

        Image.fromarray(img).save(ds_dir / "images" / f"{cid}.png")
        Image.fromarray(msk, mode="L").save(ds_dir / "masks" / f"{cid}.png")

        split = "val" if idx < 5 else "test"
        role = f"seed_{idx}" if idx < 3 else ""
        rows.append(
            {
                "dataset": ds_name,
                "canonical_id": cid,
                "img_relpath": f"images/{cid}.png",
                "mask_relpath": f"masks/{cid}.png",
                "cluster_id": f"c{idx}",
                "split": split,
                "support_seed_role": role,
            }
        )
    splits_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(splits_dir / f"{ds_name}_splits.csv", index=False)


def test_full_e2e_pipeline_cpu_smoke(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    splits_dir = tmp_path / "splits"
    out_dir = tmp_path / "outputs"
    _create_mini_polyp_dataset(data_root, splits_dir, "mini_ds")

    repo_root = Path(__file__).resolve().parents[1]
    sam_polyp_cfg = str(repo_root / "configs" / "method_sam_polyp.yaml")
    rpgsam_cfg = str(repo_root / "configs" / "method_rpgsam.yaml")

    overrides = [
        "backbone.mode=synthetic",
        "backbone.img_size=56",
        "backbone.patch_size=14",
        "backbone.sam_image_size=64",
        "model.n_fg_prototypes=4",
        "model.p_runs=2",
        "evaluation.datasets=[mini_ds]",
        "evaluation.val_seeds=[0,1]",
        "evaluation.seeds=[0,1,2]",
        "calibration_grid.margin_offset=[0.0,0.05]",
        "calibration_grid.margin_scale=[8.0]",
        "calibration_grid.bg_weight=[1.0]",
        "calibration_grid.n_bg_prototypes=[4]",
    ]

    # 1. Stage 4 Validation-only Calibration
    train_main(
        [
            "--config", sam_polyp_cfg,
            "--data-root", str(data_root),
            "--splits-dir", str(splits_dir),
            "--output-dir", str(out_dir),
            "--run-name", "calib",
            "--device", "cpu",
            "--override", *overrides,
        ]
    )
    cal_ckpt = out_dir / "calib" / "checkpoints" / "calibrated_params.json"
    assert cal_ckpt.exists()
    assert (out_dir / "calib" / "config.yaml").exists()
    assert (out_dir / "calib" / "run_metadata.json").exists()
    assert (out_dir / "calib" / "environment_freeze.txt").exists()

    # 2. Evaluate SAM-Polyp (loading calibrated params) & Save Predictions
    eval_root = out_dir / "main_eval"
    evaluate_main(
        [
            "--config", sam_polyp_cfg,
            "--checkpoint", str(cal_ckpt),
            "--data-root", str(data_root),
            "--splits-dir", str(splits_dir),
            "--split", "test",
            "--output-dir", str(eval_root),
            "--run-name", "sam_polyp",
            "--device", "cpu",
            "--save-masks",
            "--override", *overrides,
        ]
    )
    assert (eval_root / "sam_polyp" / "per_sample.csv").exists()
    assert (eval_root / "sam_polyp" / "seed_summary.csv").exists()
    assert (eval_root / "sam_polyp" / "metrics_aggregate.json").exists()
    assert (eval_root / "sam_polyp" / "predictions" / "mini_ds" / "seed_0" / "s05.png").exists()

    # 3. Evaluate Reference Baseline (RPG-SAM) + Auto Generate Main Tables
    evaluate_main(
        [
            "--config", rpgsam_cfg,
            "--data-root", str(data_root),
            "--splits-dir", str(splits_dir),
            "--split", "test",
            "--output-dir", str(eval_root),
            "--run-name", "rpgsam",
            "--device", "cpu",
            "--override", *overrides,
        ]
    )
    tables_main(
        [
            "--runs-root", str(eval_root),
            "--methods", "rpgsam", "sam_polyp",
            "--reference", "rpgsam",
            "--out-dir", str(out_dir / "tables"),
            "--table-name", "table_main",
        ]
    )
    assert (out_dir / "tables" / "table_main.md").exists()
    assert (out_dir / "tables" / "table_main.tex").exists()
    assert (out_dir / "tables" / "table_main.csv").exists()
    assert (out_dir / "tables" / "table_main_wilcoxon.json").exists()

    # 4. Run Ablations CLI
    ablations_main(
        [
            "--configs",
            str(repo_root / "configs" / "ablations" / "a0_rpgsam_baseline.yaml"),
            str(repo_root / "configs" / "ablations" / "full_sam_polyp.yaml"),
            "--reference", "a0_rpgsam_baseline",
            "--data-root", str(data_root),
            "--splits-dir", str(splits_dir),
            "--output-dir", str(out_dir / "ablations"),
            "--device", "cpu",
            "--override", *overrides,
        ]
    )
    assert (out_dir / "ablations" / "ablation_summary.csv").exists()
    assert (out_dir / "ablations" / "ablation_stat_tests.json").exists()

    # 5. Run Profiler CLI & FlopCounter verification
    profile_main(
        [
            "--config", sam_polyp_cfg,
            "--output-dir", str(out_dir / "profiling"),
            "--run-name", "sam_polyp_cpu",
            "--device", "cpu",
            "--warmup", "1",
            "--runs", "2",
            "--override", *overrides,
        ]
    )
    eff = json.loads((out_dir / "profiling" / "sam_polyp_cpu" / "efficiency.json").read_text(encoding="utf-8"))
    assert eff["latency_and_memory"]["latency_ms_mean"] >= 0.0

    tiny_mod = nn.Conv2d(3, 8, 3, padding=1)
    assert count_parameters(tiny_mod)["total_params"] == 3 * 8 * 9 + 8
    fl = measure_flops_and_macs(tiny_mod, torch.zeros((1, 3, 16, 16)))
    assert fl["flops"] is not None and fl["flops"] > 0
