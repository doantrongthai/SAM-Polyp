# SAM-Polyp: Clean, Leak-Free & Reproducible One-Shot Polyp Segmentation

Official reproducible research codebase for **1-Shot Polyp Segmentation (`SAM-Polyp`)** with full multi-seed statistical evaluation (`mean +/- std`, `95% bootstrap CI`, `paired Wilcoxon signed-rank tests`), leak-free cluster-disjoint dataset splits, unmodified official baseline adapters, and **1-notebook-per-method Google Colab Free T4 runners**.

---

## 1. Method & Paper-vs-Code Transparency

### Proposed Method (`SAM-Polyp`)
Built on frozen visual foundation models (**DINOv2 ViT-L/14** at `560x560` + **SAM2 Hiera-Large** at `1024x1024`, Turing `fp16`-safe autocast) with three isolated, validation-calibrated components in [src/sam_polyp/models/sam_polyp.py](src/sam_polyp/models/sam_polyp.py):
1. **`use_active_bg_slic` (`A1`)**: Extracts SLIC superpixel prototypes from **both** foreground support regions and background mucosa/fold regions (`n_bg_prototypes=10`), resolving a verified code discrepancy in `RPG-SAM` ([default.yaml](configs/method_rpgsam.yaml)) where `bad: 0` disabled explicit background prototype subtraction.
2. **`use_margin_affinity` (`A2`)**: Replaces per-image `softmax + double min-max [0, 1]` scaling and silent uniform `1/K` fallback with calibrated FG-BG cosine margin `sigmoid((margin - margin_offset) * margin_scale)`, tuned strictly on validation splits via `sam_polyp.cli.train`.
3. **`use_bg_guided_prompts` (`A3`)**: Seeds iterative SAM2 refinement with both positive EDT centers and high-affinity background negative anchors outside the dilated prior.

### Documented Paper-vs-Code Discrepancies in Baselines
* **`RPG-SAM` (`AlwaysHF/RPG-SAM`)**: Released `configs/default.yaml` sets `bad: 0` (leaving background subtraction unused), omits `rpgsam/data.py` (`evaluate.py` crashes on import), and hardcodes `torch.bfloat16` autocast (unsupported natively on NVIDIA T4 Turing `sm_75`). Our harness patches `fp16` auto-detection cleanly and preserves faithful `RPG-SAM` math under `configs/method_rpgsam.yaml`.
* **`SAM1 (vit_h)` vs `SAM2 (hiera_l)`**: Official repositories of `PerSAM`, `ProtoSAM`, `GF-SAM`, `MAUP`, and `Matcher` execute on **`SAM1 ViT-H`**, whereas `OP-SAM`/`RPG-SAM` papers re-ran prior baselines on `SAM2`. Each baseline notebook runs its unmodified official vendor implementation cleanly and records exact backbone metadata; **same-backbone `SAM2` comparisons** are explicitly separated from official vendor `SAM1` runs.
* **`OP-SAM` (ICCV 2025)**: Excluded from executable runs because its official repository is empty (`0` `.py` files).

---

## 2. Dataset Audit & Leak-Free Splits (`doantrongthai/polyp`)

Auditing all raw archives from `https://huggingface.co/datasets/doantrongthai/polyp` uncovered multiple data integrity issues in existing benchmarks (full machine-readable report in [splits/duplicate_audit_report.json](splits/duplicate_audit_report.json)):

| Dataset | Archive | Raw Pairs | Unique MD5 | Scene Clusters | Val / Test (Clusters) | Audited Findings |
|---|---|---:|---:|---:|---:|---|
| `kvasir` | `kvasir-seg.zip` | 1,000 | 1,000 | 707 | 211 / 789 (141 / 566) | RGB JPEG masks binarized (`>127`); 0 duplicates |
| `clinicdb` | `ClinicDB.zip` | 612 | 612 | 138 | 125 / 487 (27 / 111) | 138 non-exact binary masks; sequential frame numbering clustered before split |
| `colondb` | `ColonDB.zip` | 380 | 346 | 125 | 69 / 277 (25 / 100) | 34 exact MD5 duplicates removed (3 groups crossed raw `Train`/`Test`) |
| `bkai` | `BKAI.zip` | 999 | 996 | 568 | 187 / 809 (113 / 455) | `.png` images vs **`.jpeg` masks**; 3 duplicate MD5s crossed raw splits |
| `cvc300` | `CVC300.zip` | 66 | 58 | 30 | 24 / 34 (6 / 24) | **58/58 unique MD5s are a strict subset of `ColonDB`** (excluded from macro averages) |

* **Missing datasets not yet in `doantrongthai/polyp`:** `ETIS-LaribPolypDB` (196 images) and `PolypGen` (`C1-C6` + 4,275 negative frames). Abstention behavior on negative frames is verified only on synthetic distractors locally until `PolypGen` is added.
* **Leak-Free Guarantee:** Every `support_seed` (`seed_0..seed_4`) resides inside `val` clusters strictly disjoint from `test` (`0` shared `canonical_id`, `img_md5`, `cluster_id`, or `dhash64`), verified by `pytest tests/test_data_splits.py`.

---

## 3. Environment & Setup

### Option A: Google Colab Free T4 (15 GB VRAM) — **1 Notebook per Method**
Run directly from `notebooks/` (each mounts Google Drive to persist raw logs across sessions):
1. [notebooks/01_baseline_persam.ipynb](notebooks/01_baseline_persam.ipynb) (`PerSAM`)
2. [notebooks/02_baseline_protosam.ipynb](notebooks/02_baseline_protosam.ipynb) (`ProtoSAM`, clones `levayz/ProtoSAM`)
3. [notebooks/03_baseline_gfsam.ipynb](notebooks/03_baseline_gfsam.ipynb) (`GF-SAM`, clones `ANDYZAQ/GF-SAM`, no `detectron2` needed)
4. [notebooks/04_baseline_maup.ipynb](notebooks/04_baseline_maup.ipynb) (`MAUP`, clones `YazhouZhu19/MAUP`)
5. [notebooks/05_baseline_matcher.ipynb](notebooks/05_baseline_matcher.ipynb) (`Matcher`, clones `aim-uofa/Matcher`)
6. [notebooks/06_baseline_rpgsam.ipynb](notebooks/06_baseline_rpgsam.ipynb) (`RPG-SAM` faithful baseline on `SAM2` T4 `fp16`)
7. [notebooks/07_ours_sam_polyp.ipynb](notebooks/07_ours_sam_polyp.ipynb) (`SAM-Polyp` validation calibration + 5-seed test eval + profiling)
8. [notebooks/08_ablations_and_tables.ipynb](notebooks/08_ablations_and_tables.ipynb) (Ablations + automatic tables & figures)

### Option B: Local CPU Verification (Unit & End-to-End Smoke Tests)
```bash
pip install -r requirements-dev-cpu.txt
pip install --no-deps --no-build-isolation -e .
python -m pytest -v
```

*(Pinned CUDA dependencies for Colab / Linux GPU execution are documented in [requirements.txt](requirements.txt).)*

---

## 4. Exact Reproducibility Commands (Tables, Figures & Profiling)

> **Runtime Note:** Colab T4 GPU evaluation times depend on queue load, HuggingFace/weight download speed, and disk feature caching (`3.28 MB/image` fp16). Exact measured GPU latencies (`ms/img`) and peak VRAM (`MB`) will populate inside `outputs/profiling/*/efficiency.json` after executing the notebooks on Colab T4.

```bash
# 1. Download dataset from HF, verify SHA256 checksums, extract canonical images/masks
python -m sam_polyp.cli.prepare_data \
  --config configs/datasets.yaml --source hf \
  --zip-dir /content/polyp_zips --out-dir /content/polyp_data --splits-dir splits

# 2. Validation-only calibration for SAM-Polyp (never touches test splits)
python -m sam_polyp.cli.train \
  --config configs/method_sam_polyp.yaml \
  --data-root /content/polyp_data --output-dir outputs/calibration --run-name sam_polyp_val

# 3. 5-Seed Final Test Evaluation (SAM-Polyp & Reference RPG-SAM)
python -m sam_polyp.cli.evaluate \
  --config configs/method_sam_polyp.yaml \
  --checkpoint outputs/calibration/sam_polyp_val/checkpoints/calibrated_params.json \
  --data-root /content/polyp_data --output-dir outputs/main_eval --run-name sam_polyp --save-masks

python -m sam_polyp.cli.evaluate \
  --config configs/method_rpgsam.yaml \
  --data-root /content/polyp_data --output-dir outputs/main_eval --run-name rpgsam

# 4. Baseline Suite (requires unmodified vendor repos cloned under vendor/)
python -m sam_polyp.cli.run_baselines \
  --configs configs/baseline_persam.yaml configs/baseline_protosam.yaml \
            configs/baseline_gfsam.yaml configs/baseline_maup.yaml configs/baseline_matcher.yaml \
  --data-root /content/polyp_data --output-dir outputs/main_eval

# 5. Ablation Suite (Table 2: A0 -> A1 -> A2 -> A3 -> Full)
python -m sam_polyp.cli.run_ablations \
  --configs configs/ablations/a0_rpgsam_baseline.yaml configs/ablations/a1_active_bg_slic.yaml \
            configs/ablations/a2_margin_affinity.yaml configs/ablations/a3_bg_guided_prompts.yaml \
            configs/ablations/full_sam_polyp.yaml \
  --reference a0_rpgsam_baseline --data-root /content/polyp_data --output-dir outputs/ablations

# 6. Efficiency Profiling (Params, FLOPs/MACs, Latency, Peak VRAM)
python -m sam_polyp.cli.profile_efficiency \
  --config configs/method_sam_polyp.yaml --output-dir outputs/profiling --run-name sam_polyp

# 7. Auto-generate Publication Tables (CSV, Markdown, LaTeX, Wilcoxon, Figures)
python -m sam_polyp.cli.make_tables \
  --runs-root outputs/main_eval --reference rpgsam --out-dir outputs/tables --table-name table_main
python -m sam_polyp.cli.make_tables \
  --runs-root outputs/ablations --reference a0_rpgsam_baseline --out-dir outputs/tables --table-name table_ablations
```

---

## 5. Determinism & Remaining Sources of Nondeterminism
* `sam_polyp.utils.set_global_seed` pins `PYTHONHASHSEED`, `random`, `numpy`, `torch`, sets `cudnn.deterministic=True`, `cudnn.benchmark=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and calls `torch.use_deterministic_algorithms(True, warn_only=True)`.
* **Documented Remaining Nondeterminism:** PyTorch CUDA `bilinear`/`bicubic` interpolation backwards/forwards and some `atomicAdd`-based CUDA kernels on NVIDIA Turing (`sm_75`) may exhibit minor floating-point ULP differences (`~1e-6`), and SLIC CPU tie-breaking depends on deterministic `float32` pixel inputs.
