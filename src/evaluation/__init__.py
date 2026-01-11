"""Evaluation framework for extraction quality."""

from .metrics import (
    calculate_field_accuracy,
    calculate_extraction_completeness,
    calculate_overall_metrics,
)
from .evaluator import Evaluator
from .ground_truth import GroundTruthManager

__all__ = [
    "calculate_field_accuracy",
    "calculate_extraction_completeness",
    "calculate_overall_metrics",
    "Evaluator",
    "GroundTruthManager",
]
