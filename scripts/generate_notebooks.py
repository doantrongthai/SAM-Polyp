"""Generate 1-per-method Google Colab notebooks enforcing shared splits, Drive logging, and T4 fp16."""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK_SPECS = [
    {
        "filename": "01_baseline_persam.ipynb",
        "title": "01 - Baseline: PerSAM (ICLR 2024)",
        "run_name": "persam",
        "config": "configs/baseline_persam.yaml",
        "need_sam1": True,
        "need_sam2": False,
        "need_dinov2": False,
        "need_dinov2_weight": False,
        "vendor_repo": None,
        "extra_pip": ["git+https://github.com/facebookresearch/segment-anything.git"],
        "is_ours": False,
        "is_ablations": False,
    },
    {
        "filename": "02_baseline_protosam.ipynb",
        "title": "02 - Baseline: ProtoSAM (arXiv 2024, DINOv2-L14 + SAM-H)",
        "run_name": "protosam",
        "config": "configs/baseline_protosam.yaml",
        "need_sam1": True,
        "need_sam2": False,
        "need_dinov2": False,  # ProtoSAM loads dinov2_vitl14 via torch.hub
        "need_dinov2_weight": False,
        "vendor_repo": ("ProtoSAM", "https://github.com/levayz/ProtoSAM.git"),
        "extra_pip": ["git+https://github.com/facebookresearch/segment-anything.git", "kneed", "safetensors"],
        "is_ours": False,
        "is_ablations": False,
    },
    {
        "filename": "03_baseline_gfsam.ipynb",
        "title": "03 - Baseline: GF-SAM (NeurIPS 2024 Spotlight)",
        "run_name": "gfsam",
        "config": "configs/baseline_gfsam.yaml",
        "need_sam1": True,
        "need_sam2": False,
        "need_dinov2": False,  # GF-SAM bundles its own dinov2/ and segment_anything/
        "need_dinov2_weight": True,
        "vendor_repo": ("GF-SAM", "https://github.com/ANDYZAQ/GF-SAM.git"),
        "extra_pip": [],
        "is_ours": False,
        "is_ablations": False,
    },
    {
        "filename": "04_baseline_maup.ipynb",
        "title": "04 - Baseline: MAUP (MICCAI 2025)",
        "run_name": "maup",
        "config": "configs/baseline_maup.yaml",
        "need_sam1": True,
        "need_sam2": False,
        "need_dinov2": False,
        "need_dinov2_weight": False,
        "vendor_repo": ("MAUP", "https://github.com/YazhouZhu19/MAUP.git"),
        "extra_pip": ["git+https://github.com/facebookresearch/segment-anything.git", "transformers"],
        "is_ours": False,
        "is_ablations": False,
    },
    {
        "filename": "05_baseline_matcher.ipynb",
        "title": "05 - Baseline: Matcher (ICLR 2024 - slower iterative SAM)",
        "run_name": "matcher",
        "config": "configs/baseline_matcher.yaml",
        "need_sam1": True,
        "need_sam2": False,
        "need_dinov2": False,  # Matcher bundles its own dinov2/ and modified segment_anything/ (do not pip shadow it)
        "need_dinov2_weight": True,
        "vendor_repo": ("Matcher", "https://github.com/aim-uofa/Matcher.git"),
        "extra_pip": ["POT"],
        "is_ours": False,
        "is_ablations": False,
    },
    {
        "filename": "06_baseline_rpgsam.ipynb",
        "title": "06 - Baseline: RPG-SAM (MICCAI 2026, T4 fp16-safe)",
        "run_name": "rpgsam",
        "config": "configs/method_rpgsam.yaml",
        "need_sam1": False,
        "need_sam2": True,
        "need_dinov2": True,
        "need_dinov2_weight": True,
        "vendor_repo": None,
        "extra_pip": [],
        "is_ours": False,
        "is_ablations": False,
    },
    {
        "filename": "07_ours_sam_polyp.ipynb",
        "title": "07 - Ours: SAM-Polyp (Val Calibration + 5-Seed Eval + Profiling)",
        "run_name": "sam_polyp",
        "config": "configs/method_sam_polyp.yaml",
        "need_sam1": False,
        "need_sam2": True,
        "need_dinov2": True,
        "need_dinov2_weight": True,
        "vendor_repo": None,
        "extra_pip": [],
        "is_ours": True,
        "is_ablations": False,
    },
    {
        "filename": "08_ablations_and_tables.ipynb",
        "title": "08 - Ablation Suite + Auto Publication Tables & Figures",
        "run_name": "ablations",
        "config": "configs/ablations/full_sam_polyp.yaml",
        "need_sam1": False,
        "need_sam2": True,
        "need_dinov2": True,
        "need_dinov2_weight": True,
        "vendor_repo": None,
        "extra_pip": ["matplotlib"],
        "is_ours": False,
        "is_ablations": True,
    },
]


def _md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def build_notebook(spec: dict) -> dict:
    cells = []
    cells.append(
        _md_cell(
            f"# {spec['title']}\n\n"
            "Colab Free T4 Reproducible Runner (`fp16` auto-resolved, shared `doantrongthai/polyp` splits, "
            "Google Drive persistent output logs)."
        )
    )

    cells.append(
        _code_cell(
            "# Step 1: Check GPU and mount Google Drive so outputs persist across Colab sessions\n"
            "!nvidia-smi\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n"
            "DRIVE_ROOT = '/content/drive/MyDrive/SAM-Polyp-Outputs'"
        )
    )

    setup_lines = [
        "%cd /content",
        "![ ! -d SAM-Polyp ] && git clone https://github.com/doantrongthai/SAM-Polyp.git",
        "%cd /content/SAM-Polyp",
        "!git pull",
        "!pip install -q --no-deps --no-build-isolation -e .",
        "!pip install -q pyyaml pandas scikit-image scikit-learn scipy opencv-python huggingface_hub omegaconf tqdm pytest",
        "%env XFORMERS_DISABLED=1",
    ]
    if spec["extra_pip"]:
        for pkg in spec["extra_pip"]:
            setup_lines.append(f"!pip install -q {pkg}")
    setup_lines.append("import os; os.makedirs('vendor', exist_ok=True); os.makedirs('weights', exist_ok=True)")

    py_paths = ["/content/SAM-Polyp/src"]
    if spec["need_dinov2"]:
        setup_lines.append(
            "![ ! -d vendor/dinov2 ] && git clone --depth 1 https://github.com/facebookresearch/dinov2.git vendor/dinov2"
        )
        py_paths.append("/content/SAM-Polyp/vendor/dinov2")
    if spec.get("need_dinov2_weight"):
        setup_lines.append(
            "!wget -nc -q -P weights https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"
        )
    if spec["need_sam2"]:
        setup_lines.extend(
            [
                "![ ! -d vendor/sam2 ] && git clone --depth 1 https://github.com/facebookresearch/sam2.git vendor/sam2",
                "%cd /content/SAM-Polyp/vendor/sam2",
                "!SAM2_BUILD_CUDA=0 pip install -q --no-build-isolation -e .",
                "%cd /content/SAM-Polyp",
                "!wget -nc -q -P weights https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt",
            ]
        )
    if spec["need_sam1"]:
        setup_lines.append(
            "!wget -nc -q -P weights https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
        )
    if spec["vendor_repo"]:
        vname, vurl = spec["vendor_repo"]
        setup_lines.append(f"![ ! -d vendor/{vname} ] && git clone --depth 1 {vurl} vendor/{vname}")
        py_paths.insert(0, f"/content/SAM-Polyp/vendor/{vname}")
        if vname == "MAUP":
            setup_lines.extend(
                [
                    "!mkdir -p checkpoints && ln -sf /content/SAM-Polyp/weights/sam_vit_h_4b8939.pth checkpoints/sam_vit_h_4b8939.pth",
                    "from transformers import Dinov2Model\nDinov2Model.from_pretrained('facebook/dinov2-large').save_pretrained('./dinov2_weights')",
                ]
            )
    setup_lines.append("%env PYTHONPATH=" + ":".join(py_paths))

    cells.append(_code_cell("\n".join(setup_lines)))

    cells.append(
        _code_cell(
            "# Step 2: Download doantrongthai/polyp from HF, verify SHA256 checksums, extract cleanly, run split tests\n"
            "!python -m sam_polyp.cli.prepare_data \\\n"
            "  --config configs/datasets.yaml \\\n"
            "  --source hf \\\n"
            "  --zip-dir /content/polyp_zips \\\n"
            "  --out-dir /content/polyp_data \\\n"
            "  --splits-dir splits\n"
            "!python -m pytest tests/test_data_splits.py -v"
        )
    )

    if spec["need_sam2"]:
        sam2_override_block = (
            "import glob, os\n"
            "sam2_cfgs = glob.glob('/content/SAM-Polyp/vendor/sam2/**/sam2_hiera_l.yaml', recursive=True)\n"
            "SAM2_CFG = os.path.relpath(sam2_cfgs[0], '/content/SAM-Polyp/vendor/sam2/sam2') if sam2_cfgs else 'sam2_hiera_l.yaml'\n"
            "print('Resolved SAM2 config:', SAM2_CFG)\n"
        )
        sam2_flag = "backbone.sam2_config={SAM2_CFG}"
    else:
        sam2_override_block = "SAM2_CFG = 'configs/sam2/sam2_hiera_l.yaml'\n"
        sam2_flag = ""

    run_name = spec["run_name"]
    cfg_path = spec["config"]
    ov_smoke_prefix = f"{sam2_flag} " if sam2_flag else ""
    ov_full_flag = f" --override {sam2_flag}" if sam2_flag else ""

    if spec["is_ours"]:
        cells.append(
            _code_cell(
                sam2_override_block
                + "# Step 3: Smoke test (10 val + 10 test samples) before running full benchmark\n"
                + f"!python -m sam_polyp.cli.train --config {cfg_path} --data-root /content/polyp_data "
                + f"--output-dir /content/drive/MyDrive/SAM-Polyp-Outputs/smoke --run-name calib_smoke --max-val-samples 10 --override {ov_smoke_prefix}evaluation.datasets=[kvasir]\n"
                + f"!python -m sam_polyp.cli.evaluate --config {cfg_path} "
                + "--checkpoint /content/drive/MyDrive/SAM-Polyp-Outputs/smoke/calib_smoke/checkpoints/calibrated_params.json "
                + f"--data-root /content/polyp_data --output-dir /content/drive/MyDrive/SAM-Polyp-Outputs/smoke --run-name {run_name}_smoke --max-samples 10 --override {ov_smoke_prefix}evaluation.datasets=[kvasir]"
            )
        )
        cells.append(
            _code_cell(
                sam2_override_block
                + "# Step 4: Full Calibration on Validation ONLY (capped at 60 val queries/dataset for T4 time budget) -> Full 5-Seed Test Eval -> Profiling\n"
                + f"!python -m sam_polyp.cli.train --config {cfg_path} --data-root /content/polyp_data "
                + f"--output-dir /content/drive/MyDrive/SAM-Polyp-Outputs/calibration --run-name sam_polyp_val --max-val-samples 60{ov_full_flag}\n"
                + f"!python -m sam_polyp.cli.evaluate --config {cfg_path} "
                + "--checkpoint /content/drive/MyDrive/SAM-Polyp-Outputs/calibration/sam_polyp_val/checkpoints/calibrated_params.json "
                + f"--data-root /content/polyp_data --output-dir /content/drive/MyDrive/SAM-Polyp-Outputs/main_eval --run-name {run_name}{ov_full_flag}\n"
                + f"!python -m sam_polyp.cli.profile_efficiency --config {cfg_path} "
                + f"--output-dir /content/drive/MyDrive/SAM-Polyp-Outputs/profiling --run-name {run_name}{ov_full_flag}"
            )
        )
    elif spec["is_ablations"]:
        cells.append(
            _code_cell(
                sam2_override_block
                + "# Step 3: Run full ablation suite (A0 -> A1 -> A2 -> A3 -> Full) on T4 (resumable via --skip-existing)\n"
                + "!python -m sam_polyp.cli.run_ablations \\\n"
                + "  --configs configs/ablations/a0_rpgsam_baseline.yaml \\\n"
                + "            configs/ablations/a1_active_bg_slic.yaml \\\n"
                + "            configs/ablations/a2_margin_affinity.yaml \\\n"
                + "            configs/ablations/a3_bg_guided_prompts.yaml \\\n"
                + "            configs/ablations/full_sam_polyp.yaml \\\n"
                + "  --reference a0_rpgsam_baseline \\\n"
                + "  --data-root /content/polyp_data \\\n"
                + "  --output-dir /content/drive/MyDrive/SAM-Polyp-Outputs/ablations \\\n"
                + "  --skip-existing"
                + (f" \\\n  --override {sam2_flag}" if sam2_flag else "")
            )
        )
        cells.append(
            _code_cell(
                "# Step 4: Automatically build publication Main & Ablation tables + figures from Google Drive raw logs\n"
                "!python -m sam_polyp.cli.make_tables \\\n"
                "  --runs-root /content/drive/MyDrive/SAM-Polyp-Outputs/main_eval \\\n"
                "  --reference rpgsam \\\n"
                "  --out-dir /content/drive/MyDrive/SAM-Polyp-Outputs/tables \\\n"
                "  --table-name table_main\n\n"
                "!python -m sam_polyp.cli.make_tables \\\n"
                "  --runs-root /content/drive/MyDrive/SAM-Polyp-Outputs/ablations \\\n"
                "  --reference a0_rpgsam_baseline \\\n"
                "  --out-dir /content/drive/MyDrive/SAM-Polyp-Outputs/tables \\\n"
                "  --table-name table_ablations"
            )
        )
    else:
        cells.append(
            _code_cell(
                sam2_override_block
                + f"# Step 3: Smoke test {run_name} on 20 Kvasir test samples first\n"
                + f"!python -m sam_polyp.cli.evaluate --config {cfg_path} --data-root /content/polyp_data "
                + f"--output-dir /content/drive/MyDrive/SAM-Polyp-Outputs/smoke --run-name {run_name}_smoke --max-samples 20 --override {ov_smoke_prefix}evaluation.datasets=[kvasir] evaluation.seeds=[0]"
            )
        )
        cells.append(
            _code_cell(
                sam2_override_block
                + f"# Step 4: Full 5-seed Test Evaluation + Efficiency Profiling for {run_name}\n"
                + f"!python -m sam_polyp.cli.evaluate --config {cfg_path} --data-root /content/polyp_data "
                + f"--output-dir /content/drive/MyDrive/SAM-Polyp-Outputs/main_eval --run-name {run_name}{ov_full_flag}\n"
                + f"!python -m sam_polyp.cli.profile_efficiency --config {cfg_path} "
                + f"--output-dir /content/drive/MyDrive/SAM-Polyp-Outputs/profiling --run-name {run_name}{ov_full_flag}"
            )
        )

    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    nb_dir = Path(__file__).resolve().parents[1] / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)
    for spec in NOTEBOOK_SPECS:
        nb = build_notebook(spec)
        out = nb_dir / spec["filename"]
        out.write_text(json.dumps(nb, indent=2), encoding="utf-8")
        print("Wrote", out.name)


if __name__ == "__main__":
    main()
