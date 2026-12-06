"""Experiment execution, calibration, comparison, and profiling engine."""

from sam_polyp.engine.profiler import (
    benchmark_latency_and_memory,
    count_parameters,
    measure_flops_and_macs,
)
from sam_polyp.engine.runner import (
    aggregate_experiment_comparison,
    calibrate_on_validation,
    evaluate_method_on_dataset,
)

__all__ = [
    "aggregate_experiment_comparison",
    "benchmark_latency_and_memory",
    "calibrate_on_validation",
    "count_parameters",
    "evaluate_method_on_dataset",
    "measure_flops_and_macs",
]
