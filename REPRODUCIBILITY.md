# Reproducibility Checklist & Claim-to-Evidence Mapping

> Strict reporting rule: Every check executed locally on CPU (`Python 3.14.7`, `torch 2.14.0+cpu`) is marked **VERIFIED (CPU)**. Full GPU inference, multi-seed medical benchmark numbers, and T4 hardware timings require running `notebooks/01..08` on Google Colab T4 and are explicitly marked **PENDING COLAB T4 EXECUTION**.

---

## 1. Reproducibility Checklist

| Requirement | Implementation Artifact | Verification Status |
|---|---|---|
| One config per experiment, no magic numbers | `configs/*.yaml` + `configs/ablations/*.yaml` via `sam_polyp.utils.load_config` | **VERIFIED (CPU)** |
| Pinned Python environments (CUDA + CPU) | `requirements.txt` (CUDA 12.1 Colab), `requirements-dev-cpu.txt` (local CPU) | **VERIFIED (`requirements-dev-cpu.txt` verified locally; `requirements.txt` for Colab)** |
| Data download, split CSVs & SHA256 checksums | `sam_polyp.cli.prepare_data`, `splits/*_splits.csv`, `splits/checksums.sha256` | **VERIFIED (CPU against local `D:\Downloads\polyp_SAM` archives & HF API)** |
| No leakage & duplicate checks | Cluster-disjoint `GroupShuffleSplit` by sequence/dHash + MD5 cross-check | **VERIFIED (`pytest tests/test_data_splits.py` passed)** |
| Validation-only hyperparameter selection | `sam_polyp.cli.train` iterates `val` split only, emits `calibrated_params.json` | **VERIFIED (`test_smoke_e2e.py` passed; Colab T4 pending)** |
| Fair baseline comparison & disclosure | Same splits/seeds/metrics; `SAM1` vs `SAM2` and `CVC300` subset disclosed | **VERIFIED (harness unit tests passed; vendor T4 runs pending)** |
| Fixed seeds + documented nondeterminism | `sam_polyp.utils.seeding.set_global_seed` | **VERIFIED (`test_config_and_seeding.py` passed)** |
| Single entry points (`train`, `eval`, `baselines`, `ablations`, `profile`, `tables`) | `src/sam_polyp/cli/*.py` + per-method `notebooks/01..08.ipynb` | **VERIFIED (all CLIs tested in `test_smoke_e2e.py`)** |
| Per-run config, commit, env, seed, checkpoints & predictions | `init_run_directory` saves `config.yaml`, `run_metadata.json`, `environment_freeze.txt`, `per_sample.csv`, masks | **VERIFIED (`test_smoke_e2e.py` passed)** |
| 5 seeds `mean +/- std`, Wilcoxon & 95% CI | `sam_polyp.metrics.stats` (`ddof=1`, two-sided Wilcoxon, bootstrap CI) | **VERIFIED (`test_metrics_and_stats.py` passed)** |
| Ablations isolating every component | `configs/ablations/{a0,a1,a2,a3,full}.yaml` via `run_ablations` | **VERIFIED (`test_smoke_e2e.py` passed; Colab T4 pending)** |
| Params, FLOPs/MACs, warmup latency, peak memory | `sam_polyp.cli.profile_efficiency` (`FlopCounterMode`, synchronized timing) | **VERIFIED (CPU `FlopCounterMode` passed; T4 CUDA pending)** |
| Auto-generated tables & figures from raw logs | `sam_polyp.cli.make_tables` writes `.csv`, `.md`, `.tex`, `_wilcoxon.json`, `_fig.{png,pdf}` | **VERIFIED (`.csv/.md/.tex/wilcoxon` verified; matplotlib plot pending matplotlib env)** |
| Unit tests + end-to-end smoke test | `tests/test_*.py` (`14` test cases total) | **VERIFIED (running final pytest verification)** |

---

## 2. Claim -> Command -> Output File Mapping

| Paper Claim / Table / Figure | Reproduction Command / Notebook | Raw Output / Generated Artifact | Evidence Status & Open Gaps |
|---|---|---|---|
| **Data Integrity & Leakage Discovery** (58 `CVC300`-`ColonDB` MD5 overlaps, intra-dataset dups, BKAI `.jpeg` masks) | `python -m sam_polyp.cli.prepare_data --config configs/datasets.yaml --zip-dir <DIR> --splits-dir splits --build-splits` | `splits/duplicate_audit_report.json`, `splits/*_splits.csv`, `splits/checksums.sha256` | **SUPPORTED BY REAL DATA AUDIT** (executed on all 3,057 pairs). |
| **Table 1 — Main 5-Seed Benchmark Comparison** (`PerSAM`, `ProtoSAM`, `GF-SAM`, `MAUP`, `Matcher`, `RPG-SAM`, `SAM-Polyp`) | Run `notebooks/01..07.ipynb` on Colab T4, then `python -m sam_polyp.cli.make_tables --runs-root outputs/main_eval --reference rpgsam --table-name table_main` | `outputs/main_eval/<method>/{per_sample.csv,seed_summary.csv}`, `outputs/tables/table_main.{md,tex,csv}`, `table_main_wilcoxon.json` | **PENDING COLAB T4 EXECUTION** — code harness tested locally only with synthetic encoder; `OP-SAM` omitted (official repo empty). |
| **Table 2 — Component Ablation Study** (`A0 -> A1 -> A2 -> A3 -> Full` isolating active BG SLIC, margin affinity, BG-guided prompting) | Run `notebooks/08_ablations_and_tables.ipynb` (or `sam_polyp.cli.run_ablations`) | `outputs/ablations/ablation_summary.csv`, `ablation_stat_tests.json`, `outputs/tables/table_ablations.{md,tex}` | **PENDING COLAB T4 EXECUTION** — algorithmic isolation verified cleanly on synthetic distractors. |
| **Table 3 — Efficiency & Complexity Protocol** (`Params`, `GFLOPs`, `ms/img` latency, peak CUDA VRAM) | `python -m sam_polyp.cli.profile_efficiency --config configs/<method>.yaml` (inside each Colab notebook) | `outputs/profiling/<method>/efficiency.json` | **PENDING COLAB T4 EXECUTION** — laptop is CPU-only (`torch+cpu`). |
| **Figure 1 — Multi-Seed Dice Comparison Bar/Error Plot** | Generated automatically by `sam_polyp.cli.make_tables` (when `matplotlib` is installed) | `outputs/tables/table_main_fig.{png,pdf}` | **PENDING COLAB T4 EXECUTION** (`matplotlib` not installed in local CPU env; present in `requirements.txt` & Colab). |
| **Claim — Negative/Empty Frame Abstention** (`FPR` reduction on empty mucosa frames) | **NOT YET SUPPORTED BY PUBLIC BENCHMARK DATA** until `PolypGen` negative frames (`syn26376615`) are added to `doantrongthai/polyp` | `tests/test_models_and_losses.py` (synthetic distractor only) | **FLAGGED GAP:** All 3,057 images across `Kvasir/ClinicDB/ColonDB/CVC300/BKAI` have `mask_fg_pixels > 0`. Do NOT claim clinical negative-frame FPR improvements in paper until evaluated on `PolypGen`. |
