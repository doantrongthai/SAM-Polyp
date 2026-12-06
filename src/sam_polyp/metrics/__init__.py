"""Metrics and statistical testing package."""

from sam_polyp.metrics.segmentation import binarize_mask, compute_sample_metrics
from sam_polyp.metrics.stats import paired_bootstrap_ci, paired_wilcoxon_test, summarize_across_seeds

__all__ = [
    "binarize_mask",
    "compute_sample_metrics",
    "paired_bootstrap_ci",
    "paired_wilcoxon_test",
    "summarize_across_seeds",
]
