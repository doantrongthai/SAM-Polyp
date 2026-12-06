"""Core calibration and multi-seed evaluation engines."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
from PIL import Image
import torch

from sam_polyp.data import PolypSplitDataset
from sam_polyp.metrics import (
    compute_sample_metrics,
    paired_bootstrap_ci,
    paired_wilcoxon_test,
    summarize_across_seeds,
)
from sam_polyp.models import SAMPolypConfig, SAMPolypSegmentor
from sam_polyp.models.backbones import MaskPredictor, VisualEncoder
from sam_polyp.utils import init_run_directory, resolve_device, set_global_seed


def evaluate_method_on_dataset(
    predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], dict[str, Any]],
    data_root: str | Path,
    splits_dir: str | Path,
    dataset_name: str,
    split: str,
    seeds: list[int],
    run_dir: Path,
    save_pred_masks: bool = False,
    max_samples: int | None = None,
    device: torch.device | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run standardized multi-seed 1-shot evaluation and persist per-sample + per-seed logs."""
    per_sample_rows: list[dict[str, Any]] = []
    per_seed_rows: list[dict[str, Any]] = []

    if device is not None and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for seed_idx in seeds:
        sup = PolypSplitDataset.get_support_item(data_root, splits_dir, dataset_name, seed_index=seed_idx)
        exclude = {sup["canonical_id"]} if split == "val" else set()
        ds = PolypSplitDataset(
            data_root=data_root,
            splits_dir=splits_dir,
            dataset_name=dataset_name,
            split=split,
            exclude_canonical_ids=exclude,
            max_samples=max_samples,
        )

        seed_dices: list[float] = []
        seed_ious: list[float] = []
        seed_aucs: list[float] = []
        seed_latencies_ms: list[float] = []

        if save_pred_masks:
            mask_dir = run_dir / "predictions" / dataset_name / f"seed_{seed_idx}"
            mask_dir.mkdir(parents=True, exist_ok=True)

        for i in range(len(ds)):
            item = ds[i]
            t0 = time.perf_counter()
            out = predict_fn(sup["image_np"], sup["mask_np"], item["image_np"])
            if device is not None and device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            m = compute_sample_metrics(out["mask"], item["mask_np"], pred_score=out.get("prob_map"))
            per_sample_rows.append(
                {
                    "dataset": dataset_name,
                    "split": split,
                    "seed_index": seed_idx,
                    "support_id": sup["canonical_id"],
                    "query_id": item["canonical_id"],
                    "dice": m["dice"],
                    "iou": m["iou"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "mae": m["mae"],
                    "auc_pr": m["auc_pr"],
                    "frame_fp": m["frame_fp"],
                    "abstained": int(bool(out.get("abstained", False))),
                    "latency_ms": dt_ms,
                }
            )
            seed_dices.append(m["dice"])
            seed_ious.append(m["iou"])
            if not np.isnan(m["auc_pr"]):
                seed_aucs.append(m["auc_pr"])
            seed_latencies_ms.append(dt_ms)

            if save_pred_masks:
                mask_u8 = (out["mask"].astype(np.uint8)) * 255
                Image.fromarray(mask_u8, mode="L").save(mask_dir / f"{item['canonical_id']}.png")

        per_seed_rows.append(
            {
                "dataset": dataset_name,
                "split": split,
                "seed_index": seed_idx,
                "support_id": sup["canonical_id"],
                "n_queries": len(ds),
                "mean_dice": float(np.mean(seed_dices)) if seed_dices else float("nan"),
                "mean_iou": float(np.mean(seed_ious)) if seed_ious else float("nan"),
                "mean_auc_pr": float(np.mean(seed_aucs)) if seed_aucs else float("nan"),
                "mean_latency_ms": float(np.mean(seed_latencies_ms)) if seed_latencies_ms else float("nan"),
            }
        )

    sample_df = pd.DataFrame(per_sample_rows)
    seed_df = pd.DataFrame(per_seed_rows)
    return sample_df, seed_df


def calibrate_on_validation(
    encoder: VisualEncoder,
    predictor: MaskPredictor,
    base_cfg: dict[str, Any],
    data_root: str | Path,
    splits_dir: str | Path,
    val_datasets: list[str],
    val_seeds: list[int],
    run_dir: Path,
    max_val_samples: int | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Select best margin/prior hyperparameters strictly on validation splits (zero test access)."""
    grid = base_cfg.get("calibration_grid", {})
    offsets = grid.get("margin_offset", [0.05])
    scales = grid.get("margin_scale", [8.0])
    bg_weights = grid.get("bg_weight", [1.0])
    n_bgs = grid.get("n_bg_prototypes", [10])

    trials: list[dict[str, Any]] = []
    best_score = -1.0
    best_params: dict[str, Any] = {}

    for m_off, m_scale, bg_w, n_bg in itertools.product(offsets, scales, bg_weights, n_bgs):
        model_dict = dict(base_cfg["model"])
        model_dict.update(
            {
                "margin_offset": float(m_off),
                "margin_scale": float(m_scale),
                "bg_weight": float(bg_w),
                "n_bg_prototypes": int(n_bg),
            }
        )
        m_cfg = SAMPolypConfig.from_dict(model_dict)
        segmentor = SAMPolypSegmentor(encoder, predictor, m_cfg)

        all_seed_dices: list[float] = []
        for ds_name in val_datasets:
            _, seed_df = evaluate_method_on_dataset(
                predict_fn=segmentor.predict_one_shot,
                data_root=data_root,
                splits_dir=splits_dir,
                dataset_name=ds_name,
                split="val",
                seeds=val_seeds,
                run_dir=run_dir,
                save_pred_masks=False,
                max_samples=max_val_samples,
                device=device,
            )
            all_seed_dices.extend(seed_df["mean_dice"].tolist())

        mean_val_dice = float(np.mean(all_seed_dices))
        trial = {
            "margin_offset": float(m_off),
            "margin_scale": float(m_scale),
            "bg_weight": float(bg_w),
            "n_bg_prototypes": int(n_bg),
            "val_mean_dice": mean_val_dice,
        }
        trials.append(trial)
        if mean_val_dice > best_score:
            best_score = mean_val_dice
            best_params = trial

    pd.DataFrame(trials).to_csv(run_dir / "calibration_trials.csv", index=False)
    ckpt_path = run_dir / "checkpoints" / "calibrated_params.json"
    ckpt_path.write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    return best_params


def aggregate_experiment_comparison(
    eval_dirs: dict[str, Path],
    reference_method: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate raw multi-seed CSV logs across methods and compute Wilcoxon tests + 95% CIs."""
    summary_rows: list[dict[str, Any]] = []
    per_sample_by_method: dict[str, pd.DataFrame] = {}

    for method_name, rdir in eval_dirs.items():
        seed_csv = rdir / "seed_summary.csv"
        sample_csv = rdir / "per_sample.csv"
        if not seed_csv.exists() or not sample_csv.exists():
            raise FileNotFoundError(f"Missing evaluation logs in {rdir}")

        sdf = pd.read_csv(seed_csv)
        pdf = pd.read_csv(sample_csv)
        per_sample_by_method[method_name] = pdf

        for ds_name, grp in sdf.groupby("dataset", sort=True):
            d_stats = summarize_across_seeds(grp["mean_dice"].tolist())
            i_stats = summarize_across_seeds(grp["mean_iou"].tolist())
            summary_rows.append(
                {
                    "method": method_name,
                    "dataset": ds_name,
                    "n_seeds": d_stats["n"],
                    "dice_mean": d_stats["mean"],
                    "dice_std": d_stats["std"],
                    "dice_ci_low": d_stats["ci_low"],
                    "dice_ci_high": d_stats["ci_high"],
                    "iou_mean": i_stats["mean"],
                    "iou_std": i_stats["std"],
                    "latency_ms_mean": float(grp["mean_latency_ms"].mean()),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    stat_tests: dict[str, Any] = {}
    if reference_method in per_sample_by_method:
        ref_df = per_sample_by_method[reference_method]
        for method_name, mdf in per_sample_by_method.items():
            if method_name == reference_method:
                continue
            stat_tests[method_name] = {}
            for ds_name in sorted(ref_df["dataset"].unique()):
                r_sub = ref_df[ref_df["dataset"] == ds_name].sort_values(["seed_index", "query_id"])
                m_sub = mdf[mdf["dataset"] == ds_name].sort_values(["seed_index", "query_id"])
                if len(r_sub) == len(m_sub) and len(r_sub) > 0:
                    w = paired_wilcoxon_test(m_sub["dice"].tolist(), r_sub["dice"].tolist())
                    ci = paired_bootstrap_ci(m_sub["dice"].tolist(), r_sub["dice"].tolist())
                    stat_tests[method_name][ds_name] = {**w, "diff_ci_low": ci["ci_low"], "diff_ci_high": ci["ci_high"]}

    return summary_df, stat_tests
