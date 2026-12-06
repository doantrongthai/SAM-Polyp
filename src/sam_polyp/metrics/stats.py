"""Statistical aggregation: mean +- std, bootstrap 95% CI, and paired Wilcoxon tests."""

from __future__ import annotations

import numpy as np
from scipy import stats


def summarize_across_seeds(seed_values: list[float], confidence: float = 0.95, n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    """Summarize multi-seed metrics as mean, sample std (ddof=1), and bootstrap CI over seed scores."""
    arr = np.asarray(seed_values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("seed_values must be non-empty.")
    mean_val = float(arr.mean())
    std_val = float(arr.std(ddof=1)) if arr.size > 1 else 0.0

    if arr.size == 1:
        ci_low, ci_high = mean_val, mean_val
    else:
        rng = np.random.default_rng(seed)
        boots = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
        alpha = (1.0 - confidence) / 2.0
        ci_low = float(np.quantile(boots, alpha))
        ci_high = float(np.quantile(boots, 1.0 - alpha))

    return {
        "n": int(arr.size),
        "mean": mean_val,
        "std": std_val,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def paired_wilcoxon_test(scores_a: list[float], scores_b: list[float]) -> dict[str, float]:
    """Run paired two-sided Wilcoxon signed-rank test on per-sample scores (`scores_a` vs `scores_b`)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1D arrays of equal shape.")

    diff = a - b
    mean_diff = float(diff.mean())
    if np.allclose(diff, 0.0):
        return {"mean_diff": 0.0, "statistic": 0.0, "p_value": 1.0}

    res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {
        "mean_diff": mean_diff,
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def paired_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap confidence interval for mean difference (`scores_a - scores_b`)."""
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    if diff.size == 0:
        raise ValueError("Input score arrays must be non-empty.")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boot_means = diff[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.quantile(boot_means, alpha)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha)),
    }
