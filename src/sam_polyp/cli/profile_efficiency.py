"""Single entry point measuring Params, FLOPs/MACs, warmup latency, and peak memory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sam_polyp.cli.factory import build_segmentor_or_baseline
from sam_polyp.engine import benchmark_latency_and_memory, count_parameters, measure_flops_and_macs
from sam_polyp.models import SAMPolypSegmentor
from sam_polyp.utils import init_run_directory, load_config, resolve_device, set_global_seed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Profile Params, FLOPs/MACs, latency, and peak VRAM.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default="outputs/profiling")
    parser.add_argument("--run-name", default="profile")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args(argv)

    cfg = load_config(args.config, overrides=args.override)
    seed_info = set_global_seed(int(cfg.get("seed", 42)), deterministic=bool(cfg.get("deterministic", True)))
    device = resolve_device(args.device)
    run_dir = init_run_directory(args.output_dir, args.run_name, cfg, seed_info, device, Path(__file__).resolve().parents[3])

    model, enc, pred = build_segmentor_or_baseline(cfg, device)
    h = int(cfg.get("backbone", {}).get("img_size", 560))
    sup_img = np.zeros((h, h, 3), dtype=np.uint8)
    sup_img[h // 4 : 3 * h // 4, h // 4 : 3 * h // 4] = 200
    sup_msk = np.zeros((h, h), dtype=np.uint8)
    sup_msk[h // 4 : 3 * h // 4, h // 4 : 3 * h // 4] = 1
    qry_img = sup_img.copy()

    def _step() -> None:
        model.predict_one_shot(sup_img, sup_msk, qry_img)

    latency_mem = benchmark_latency_and_memory(_step, device=device, warmup=args.warmup, runs=args.runs)

    params_info: dict[str, dict[str, int]] = {}
    flops_info: dict[str, dict] = {}
    if enc is not None and hasattr(enc, "model"):
        params_info["dinov2_encoder"] = count_parameters(enc.model)
        flops_info["dinov2_encoder"] = measure_flops_and_macs(enc.model, torch.zeros((1, 3, h, h), device=device))
    if pred is not None and hasattr(pred, "predictor") and hasattr(pred.predictor, "model"):
        params_info["sam_predictor"] = count_parameters(pred.predictor.model)

    report = {
        "method": args.run_name,
        "protocol": {
            "encoder_resolution": f"{h}x{h}",
            "sam_resolution": f"{cfg.get('backbone', {}).get('sam_image_size', 1024)}x{cfg.get('backbone', {}).get('sam_image_size', 1024)}",
            "precision": cfg.get("backbone", {}).get("precision", "auto"),
            "batch_size": 1,
            "hardware": str(device),
        },
        "latency_and_memory": latency_mem,
        "parameters": params_info,
        "flops": flops_info,
    }
    (run_dir / "efficiency.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
