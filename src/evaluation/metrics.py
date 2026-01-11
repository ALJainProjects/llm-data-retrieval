"""Evaluation metrics for extraction quality.

Provides various metrics to assess the accuracy and completeness
of LLM-based extractions against ground truth.
"""

from dataclasses import dataclass
from typing import Any, Optional

from ..models.schemas import (
    DILILikelihood,
    DoseInfo,
    DrugExtraction,
    InjuryPattern,
    OnsetTime,
    RegulatoryStatus,
    RiskFactor,
)


@dataclass
class FieldMetrics:
    """Metrics for a single field."""

    field_name: str
    total_comparisons: int = 0
    exact_matches: int = 0
    fuzzy_matches: int = 0
    missing_in_prediction: int = 0
    missing_in_ground_truth: int = 0
    mismatches: int = 0

    @property
    def accuracy(self) -> float:
        """Calculate exact match accuracy."""
        if self.total_comparisons == 0:
            return 0.0
        return self.exact_matches / self.total_comparisons

    @property
    def fuzzy_accuracy(self) -> float:
        """Calculate fuzzy match accuracy."""
        if self.total_comparisons == 0:
            return 0.0
        return (self.exact_matches + self.fuzzy_matches) / self.total_comparisons

    @property
    def recall(self) -> float:
        """Calculate recall (among ground truth values that exist)."""
        total_gt_present = self.total_comparisons - self.missing_in_ground_truth
        if total_gt_present == 0:
            return 0.0
        return self.exact_matches / total_gt_present

    @property
    def precision(self) -> float:
        """Calculate precision (among predictions that exist)."""
        total_pred_present = self.total_comparisons - self.missing_in_prediction
        if total_pred_present == 0:
            return 0.0
        return self.exact_matches / total_pred_present

    @property
    def f1(self) -> float:
        """Calculate F1 score."""
        if self.precision + self.recall == 0:
            return 0.0
        return 2 * (self.precision * self.recall) / (self.precision + self.recall)


@dataclass
class OverallMetrics:
    """Aggregate metrics across all fields."""

    field_metrics: dict[str, FieldMetrics]
    total_drugs: int = 0

    @property
    def overall_accuracy(self) -> float:
        """Calculate overall exact match accuracy."""
        total_comparisons = sum(m.total_comparisons for m in self.field_metrics.values())
        total_matches = sum(m.exact_matches for m in self.field_metrics.values())
        if total_comparisons == 0:
            return 0.0
        return total_matches / total_comparisons

    @property
    def average_field_accuracy(self) -> float:
        """Calculate average accuracy across fields."""
        accuracies = [m.accuracy for m in self.field_metrics.values() if m.total_comparisons > 0]
        if not accuracies:
            return 0.0
        return sum(accuracies) / len(accuracies)

    @property
    def average_f1(self) -> float:
        """Calculate average F1 across fields."""
        f1s = [m.f1 for m in self.field_metrics.values() if m.total_comparisons > 0]
        if not f1s:
            return 0.0
        return sum(f1s) / len(f1s)


def compare_strings(pred: Optional[str], gt: Optional[str], case_sensitive: bool = False) -> tuple[bool, bool]:
    """Compare two strings for exact and fuzzy match.

    Args:
        pred: Predicted value
        gt: Ground truth value
        case_sensitive: Whether comparison is case-sensitive

    Returns:
        Tuple of (exact_match, fuzzy_match)
    """
    if pred is None and gt is None:
        return True, True
    if pred is None or gt is None:
        return False, False

    if not case_sensitive:
        pred = pred.lower().strip()
        gt = gt.lower().strip()
    else:
        pred = pred.strip()
        gt = gt.strip()

    exact = pred == gt

    # Fuzzy match: check if one contains the other
    fuzzy = exact or pred in gt or gt in pred

    return exact, fuzzy


def compare_enums(pred: Optional[Any], gt: Optional[Any]) -> tuple[bool, bool]:
    """Compare two enum values.

    Args:
        pred: Predicted enum value
        gt: Ground truth enum value

    Returns:
        Tuple of (exact_match, fuzzy_match)
    """
    if pred is None and gt is None:
        return True, True
    if pred is None or gt is None:
        return False, False

    # Convert to string values if needed
    pred_val = pred.value if hasattr(pred, "value") else str(pred)
    gt_val = gt.value if hasattr(gt, "value") else str(gt)

    exact = pred_val == gt_val
    return exact, exact  # No fuzzy match for enums


def compare_floats(
    pred: Optional[float],
    gt: Optional[float],
    relative_tolerance: float = 0.1,
    absolute_tolerance: float = 0.05,
) -> tuple[bool, bool]:
    """Compare two float values with tolerance.

    Args:
        pred: Predicted value
        gt: Ground truth value
        relative_tolerance: Relative tolerance (default 10%)
        absolute_tolerance: Absolute tolerance (default 0.05)

    Returns:
        Tuple of (exact_match, fuzzy_match)
    """
    if pred is None and gt is None:
        return True, True
    if pred is None or gt is None:
        return False, False

    # Exact match (within float precision)
    exact = abs(pred - gt) < 1e-9

    # Fuzzy match (within tolerance)
    if gt != 0:
        relative_diff = abs(pred - gt) / abs(gt)
        fuzzy = relative_diff <= relative_tolerance or abs(pred - gt) <= absolute_tolerance
    else:
        fuzzy = abs(pred - gt) <= absolute_tolerance

    return exact, fuzzy


def compare_booleans(pred: Optional[bool], gt: Optional[bool]) -> tuple[bool, bool]:
    """Compare two boolean values.

    Args:
        pred: Predicted value
        gt: Ground truth value

    Returns:
        Tuple of (exact_match, fuzzy_match)
    """
    if pred is None and gt is None:
        return True, True
    if pred is None or gt is None:
        return False, False

    exact = pred == gt
    return exact, exact


def compare_dose_info(pred: Optional[DoseInfo], gt: Optional[DoseInfo]) -> tuple[bool, bool]:
    """Compare two dose information objects.

    Args:
        pred: Predicted dose info
        gt: Ground truth dose info

    Returns:
        Tuple of (exact_match, fuzzy_match)
    """
    if pred is None and gt is None:
        return True, True
    if pred is None or gt is None:
        return False, False

    # Compare value with tolerance
    value_exact, value_fuzzy = compare_floats(pred.value, gt.value)

    # Compare unit (case-insensitive)
    unit_exact, unit_fuzzy = compare_strings(pred.unit, gt.unit)

    exact = value_exact and unit_exact
    fuzzy = value_fuzzy and unit_fuzzy

    return exact, fuzzy


def compare_onset_time(pred: Optional[OnsetTime], gt: Optional[OnsetTime]) -> tuple[bool, bool]:
    """Compare two onset time objects.

    Args:
        pred: Predicted onset time
        gt: Ground truth onset time

    Returns:
        Tuple of (exact_match, fuzzy_match)
    """
    if pred is None and gt is None:
        return True, True
    if pred is None or gt is None:
        return False, False

    # Compare any non-null values
    comparisons = []

    if pred.min_value is not None or gt.min_value is not None:
        comparisons.append(compare_floats(pred.min_value, gt.min_value))
    if pred.max_value is not None or gt.max_value is not None:
        comparisons.append(compare_floats(pred.max_value, gt.max_value))
    if pred.typical_value is not None or gt.typical_value is not None:
        comparisons.append(compare_floats(pred.typical_value, gt.typical_value))

    if not comparisons:
        return True, True

    exact = all(c[0] for c in comparisons)
    fuzzy = all(c[1] for c in comparisons)

    return exact, fuzzy


def compare_risk_factors(
    pred: Optional[list[RiskFactor]], gt: Optional[list[RiskFactor]]
) -> tuple[bool, bool]:
    """Compare two lists of risk factors.

    Args:
        pred: Predicted risk factors
        gt: Ground truth risk factors

    Returns:
        Tuple of (exact_match, fuzzy_match)
    """
    if pred is None and gt is None:
        return True, True
    if pred is None or gt is None:
        return False, False

    if len(pred) != len(gt):
        return False, False

    # Extract factor names
    pred_factors = {rf.factor.lower().strip() for rf in pred}
    gt_factors = {rf.factor.lower().strip() for rf in gt}

    exact = pred_factors == gt_factors

    # Fuzzy: check overlap
    if not gt_factors:
        fuzzy = not pred_factors
    else:
        overlap = len(pred_factors & gt_factors) / len(gt_factors)
        fuzzy = overlap >= 0.5

    return exact, fuzzy


def calculate_field_accuracy(
    predictions: list[DrugExtraction],
    ground_truth: list[DrugExtraction],
) -> dict[str, FieldMetrics]:
    """Calculate per-field accuracy metrics.

    Args:
        predictions: List of predicted extractions
        ground_truth: List of ground truth extractions

    Returns:
        Dict mapping field names to their metrics
    """
    # Build ground truth lookup
    gt_lookup = {gt.drug_name.lower(): gt for gt in ground_truth}

    # Initialize metrics for each field
    fields = [
        "dili_likelihood_score",
        "injury_pattern",
        "fraction_patients_with_enzyme_elevation",
        "fraction_patients_with_dili",
        "risk_factors",
        "safe_dose",
        "toxic_dose",
        "onset_time",
        "peak_alt",
        "peak_alp",
        "r_ratio",
        "bilirubin_peak",
        "is_immune_mediated",
        "regulatory_status",
    ]

    metrics = {field: FieldMetrics(field_name=field) for field in fields}

    # Compare each prediction against ground truth
    for pred in predictions:
        gt = gt_lookup.get(pred.drug_name.lower())
        if gt is None:
            continue

        for field in fields:
            pred_val = getattr(pred, field)
            gt_val = getattr(gt, field)

            metrics[field].total_comparisons += 1

            # Track missing values
            if pred_val is None:
                metrics[field].missing_in_prediction += 1
            if gt_val is None:
                metrics[field].missing_in_ground_truth += 1

            # Compare based on field type
            if field in ("dili_likelihood_score", "injury_pattern", "regulatory_status"):
                exact, fuzzy = compare_enums(pred_val, gt_val)
            elif field in (
                "fraction_patients_with_enzyme_elevation",
                "fraction_patients_with_dili",
                "peak_alt",
                "peak_alp",
                "r_ratio",
                "bilirubin_peak",
            ):
                exact, fuzzy = compare_floats(pred_val, gt_val)
            elif field == "is_immune_mediated":
                exact, fuzzy = compare_booleans(pred_val, gt_val)
            elif field in ("safe_dose", "toxic_dose"):
                exact, fuzzy = compare_dose_info(pred_val, gt_val)
            elif field == "onset_time":
                exact, fuzzy = compare_onset_time(pred_val, gt_val)
            elif field == "risk_factors":
                exact, fuzzy = compare_risk_factors(pred_val, gt_val)
            else:
                exact, fuzzy = False, False

            if exact:
                metrics[field].exact_matches += 1
            elif fuzzy:
                metrics[field].fuzzy_matches += 1
            elif pred_val is not None and gt_val is not None:
                metrics[field].mismatches += 1

    return metrics


def calculate_extraction_completeness(extractions: list[DrugExtraction]) -> dict[str, float]:
    """Calculate completeness of extractions by field.

    Args:
        extractions: List of extractions

    Returns:
        Dict mapping field names to completeness (0-1)
    """
    if not extractions:
        return {}

    fields = [
        "dili_likelihood_score",
        "injury_pattern",
        "fraction_patients_with_enzyme_elevation",
        "fraction_patients_with_dili",
        "risk_factors",
        "safe_dose",
        "toxic_dose",
        "onset_time",
        "peak_alt",
        "peak_alp",
        "r_ratio",
        "bilirubin_peak",
        "is_immune_mediated",
        "regulatory_status",
    ]

    completeness = {}
    for field in fields:
        non_null = sum(1 for e in extractions if getattr(e, field) is not None)
        completeness[field] = non_null / len(extractions)

    return completeness


def calculate_overall_metrics(
    predictions: list[DrugExtraction],
    ground_truth: list[DrugExtraction],
) -> OverallMetrics:
    """Calculate overall evaluation metrics.

    Args:
        predictions: List of predicted extractions
        ground_truth: List of ground truth extractions

    Returns:
        OverallMetrics with all computed metrics
    """
    field_metrics = calculate_field_accuracy(predictions, ground_truth)
    return OverallMetrics(
        field_metrics=field_metrics,
        total_drugs=len(predictions),
    )


def calculate_confidence_calibration(
    results: list[tuple[float, bool]],
    num_bins: int = 10,
) -> dict[str, list[float]]:
    """Calculate confidence calibration statistics.

    Args:
        results: List of (confidence, is_correct) tuples
        num_bins: Number of calibration bins

    Returns:
        Dict with calibration data (bin_midpoints, accuracies, counts)
    """
    if not results:
        return {"bin_midpoints": [], "accuracies": [], "counts": []}

    # Bin results by confidence
    bins = [[] for _ in range(num_bins)]
    for conf, correct in results:
        bin_idx = min(int(conf * num_bins), num_bins - 1)
        bins[bin_idx].append(correct)

    # Calculate stats per bin
    bin_midpoints = [(i + 0.5) / num_bins for i in range(num_bins)]
    accuracies = []
    counts = []

    for bin_results in bins:
        counts.append(len(bin_results))
        if bin_results:
            accuracies.append(sum(bin_results) / len(bin_results))
        else:
            accuracies.append(0.0)

    return {
        "bin_midpoints": bin_midpoints,
        "accuracies": accuracies,
        "counts": counts,
    }
