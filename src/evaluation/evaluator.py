"""Evaluator for extraction quality assessment.

Orchestrates evaluation of extractions against ground truth,
computing metrics and generating evaluation reports.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..models.schemas import BatchExtractionResult, DrugExtraction, ExtractionResult
from ..utils.logging_config import get_logger
from .ground_truth import GroundTruthManager
from .metrics import (
    FieldMetrics,
    OverallMetrics,
    calculate_confidence_calibration,
    calculate_extraction_completeness,
    calculate_field_accuracy,
    calculate_overall_metrics,
)

logger = get_logger(__name__)


@dataclass
class EvaluationResult:
    """Complete evaluation result."""

    # Core metrics
    overall_metrics: OverallMetrics
    completeness: dict[str, float]

    # Provider-specific metrics (when comparing multiple providers)
    provider_metrics: dict[str, OverallMetrics] = field(default_factory=dict)

    # Calibration analysis
    calibration: dict[str, list[float]] = field(default_factory=dict)

    # Error analysis
    error_samples: list[dict] = field(default_factory=list)

    # Metadata
    evaluated_at: datetime = field(default_factory=datetime.utcnow)
    num_predictions: int = 0
    num_ground_truth: int = 0


class Evaluator:
    """Evaluates extraction quality against ground truth."""

    def __init__(self, ground_truth_path: Optional[Path] = None):
        """Initialize evaluator.

        Args:
            ground_truth_path: Path to ground truth annotations
        """
        self.gt_manager = GroundTruthManager(ground_truth_path)

    def evaluate(
        self,
        results: list[ExtractionResult] | BatchExtractionResult,
        include_error_analysis: bool = True,
        max_error_samples: int = 10,
    ) -> EvaluationResult:
        """Evaluate extractions against ground truth.

        Args:
            results: Extraction results to evaluate
            include_error_analysis: Include detailed error analysis
            max_error_samples: Maximum number of error samples to include

        Returns:
            EvaluationResult with all metrics
        """
        # Normalize input
        if isinstance(results, BatchExtractionResult):
            result_list = results.results
        else:
            result_list = results

        # Get predictions for drugs that have ground truth
        gt_drugs = set(self.gt_manager.get_drug_names())
        filtered_results = [r for r in result_list if r.extraction.drug_name in gt_drugs]

        if not filtered_results:
            logger.warning("No predictions match ground truth drugs")
            return EvaluationResult(
                overall_metrics=OverallMetrics(field_metrics={}, total_drugs=0),
                completeness={},
                num_predictions=len(result_list),
                num_ground_truth=len(gt_drugs),
            )

        # Extract predictions
        predictions = [r.extraction for r in filtered_results]
        ground_truth = self.gt_manager.get_all()

        # Calculate overall metrics
        overall_metrics = calculate_overall_metrics(predictions, ground_truth)

        # Calculate completeness
        completeness = calculate_extraction_completeness(predictions)

        # Build calibration data
        calibration = self._compute_calibration(filtered_results, ground_truth)

        # Build error analysis
        error_samples = []
        if include_error_analysis:
            error_samples = self._analyze_errors(
                filtered_results, ground_truth, max_samples=max_error_samples
            )

        return EvaluationResult(
            overall_metrics=overall_metrics,
            completeness=completeness,
            calibration=calibration,
            error_samples=error_samples,
            num_predictions=len(result_list),
            num_ground_truth=len(gt_drugs),
        )

    def evaluate_by_provider(
        self,
        results_by_provider: dict[str, list[ExtractionResult] | BatchExtractionResult],
    ) -> dict[str, EvaluationResult]:
        """Evaluate multiple providers' results.

        Args:
            results_by_provider: Dict mapping provider names to their results

        Returns:
            Dict mapping provider names to their evaluation results
        """
        evaluations = {}
        for provider, results in results_by_provider.items():
            evaluations[provider] = self.evaluate(results)
        return evaluations

    def compare_providers(
        self,
        results_by_provider: dict[str, list[ExtractionResult] | BatchExtractionResult],
    ) -> dict:
        """Compare extraction quality across providers.

        Args:
            results_by_provider: Dict mapping provider names to their results

        Returns:
            Comparison summary
        """
        evaluations = self.evaluate_by_provider(results_by_provider)

        comparison = {
            "providers": list(evaluations.keys()),
            "overall_accuracy": {},
            "average_f1": {},
            "field_comparison": {},
        }

        for provider, eval_result in evaluations.items():
            comparison["overall_accuracy"][provider] = eval_result.overall_metrics.overall_accuracy
            comparison["average_f1"][provider] = eval_result.overall_metrics.average_f1

        # Compare fields
        all_fields = set()
        for eval_result in evaluations.values():
            all_fields.update(eval_result.overall_metrics.field_metrics.keys())

        for field_name in all_fields:
            comparison["field_comparison"][field_name] = {}
            for provider, eval_result in evaluations.items():
                if field_name in eval_result.overall_metrics.field_metrics:
                    metrics = eval_result.overall_metrics.field_metrics[field_name]
                    comparison["field_comparison"][field_name][provider] = {
                        "accuracy": metrics.accuracy,
                        "f1": metrics.f1,
                    }

        return comparison

    def _compute_calibration(
        self,
        results: list[ExtractionResult],
        ground_truth: list[DrugExtraction],
    ) -> dict[str, list[float]]:
        """Compute confidence calibration data."""
        gt_lookup = {gt.drug_name.lower(): gt for gt in ground_truth}

        # Collect (confidence, is_correct) pairs
        calibration_data = []

        for result in results:
            gt = gt_lookup.get(result.extraction.drug_name.lower())
            if gt is None:
                continue

            # Check DILI likelihood score (most important field)
            pred_dili = result.extraction.dili_likelihood_score
            gt_dili = gt.dili_likelihood_score

            if pred_dili is not None and gt_dili is not None:
                conf = result.confidence.dili_likelihood_score or 0.5
                is_correct = pred_dili == gt_dili
                calibration_data.append((conf, is_correct))

        return calculate_confidence_calibration(calibration_data)

    def _analyze_errors(
        self,
        results: list[ExtractionResult],
        ground_truth: list[DrugExtraction],
        max_samples: int = 10,
    ) -> list[dict]:
        """Analyze errors for debugging."""
        gt_lookup = {gt.drug_name.lower(): gt for gt in ground_truth}
        error_samples = []

        for result in results:
            gt = gt_lookup.get(result.extraction.drug_name.lower())
            if gt is None:
                continue

            # Check for DILI mismatch (most important)
            pred_dili = result.extraction.dili_likelihood_score
            gt_dili = gt.dili_likelihood_score

            if pred_dili != gt_dili and pred_dili is not None and gt_dili is not None:
                error_samples.append({
                    "drug_name": result.extraction.drug_name,
                    "field": "dili_likelihood_score",
                    "predicted": pred_dili.value if pred_dili else None,
                    "ground_truth": gt_dili.value if gt_dili else None,
                    "confidence": result.confidence.dili_likelihood_score,
                })

            # Check other fields...
            if len(error_samples) >= max_samples:
                break

        return error_samples


def run_evaluation(
    results_path: Path,
    ground_truth_path: Optional[Path] = None,
) -> EvaluationResult:
    """Convenience function to run evaluation.

    Args:
        results_path: Path to extraction results JSON
        ground_truth_path: Path to ground truth annotations

    Returns:
        EvaluationResult
    """
    import json

    from ..models.schemas import BatchExtractionResult

    with open(results_path) as f:
        data = json.load(f)

    batch_result = BatchExtractionResult.model_validate(data)
    evaluator = Evaluator(ground_truth_path)
    return evaluator.evaluate(batch_result)
