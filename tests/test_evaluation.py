"""Tests for evaluation framework."""

import pytest

from src.models.schemas import (
    DILILikelihood,
    DoseInfo,
    DrugExtraction,
    InjuryPattern,
    OnsetTime,
    RiskFactor,
)
from src.evaluation.metrics import (
    compare_strings,
    compare_enums,
    compare_floats,
    compare_booleans,
    compare_dose_info,
    compare_onset_time,
    compare_risk_factors,
    calculate_field_accuracy,
    calculate_extraction_completeness,
    calculate_overall_metrics,
)
from src.evaluation.ground_truth import GroundTruthManager


class TestComparisonFunctions:
    """Tests for comparison helper functions."""

    def test_compare_strings_exact_match(self):
        """Test exact string comparison."""
        exact, fuzzy = compare_strings("hello", "hello")
        assert exact is True
        assert fuzzy is True

    def test_compare_strings_case_insensitive(self):
        """Test case-insensitive comparison."""
        exact, fuzzy = compare_strings("Hello", "hello", case_sensitive=False)
        assert exact is True

    def test_compare_strings_fuzzy_match(self):
        """Test fuzzy string matching."""
        exact, fuzzy = compare_strings("hello world", "hello")
        assert exact is False
        assert fuzzy is True  # "hello" is contained in "hello world"

    def test_compare_strings_none_values(self):
        """Test comparison with None values."""
        exact, fuzzy = compare_strings(None, None)
        assert exact is True

        exact, fuzzy = compare_strings("hello", None)
        assert exact is False
        assert fuzzy is False

    def test_compare_enums_match(self):
        """Test enum comparison with match."""
        exact, fuzzy = compare_enums(DILILikelihood.A, DILILikelihood.A)
        assert exact is True

    def test_compare_enums_mismatch(self):
        """Test enum comparison with mismatch."""
        exact, fuzzy = compare_enums(DILILikelihood.A, DILILikelihood.B)
        assert exact is False

    def test_compare_floats_exact(self):
        """Test exact float comparison."""
        exact, fuzzy = compare_floats(1.0, 1.0)
        assert exact is True

    def test_compare_floats_within_tolerance(self):
        """Test float comparison within tolerance."""
        exact, fuzzy = compare_floats(1.0, 1.05, relative_tolerance=0.1)
        assert exact is False
        assert fuzzy is True

    def test_compare_floats_outside_tolerance(self):
        """Test float comparison outside tolerance."""
        exact, fuzzy = compare_floats(1.0, 1.5, relative_tolerance=0.1)
        assert exact is False
        assert fuzzy is False

    def test_compare_booleans(self):
        """Test boolean comparison."""
        exact, _ = compare_booleans(True, True)
        assert exact is True

        exact, _ = compare_booleans(True, False)
        assert exact is False

    def test_compare_dose_info_match(self):
        """Test dose info comparison."""
        dose1 = DoseInfo(value=500, unit="mg")
        dose2 = DoseInfo(value=500, unit="mg")
        exact, fuzzy = compare_dose_info(dose1, dose2)
        assert exact is True

    def test_compare_dose_info_fuzzy(self):
        """Test dose info fuzzy comparison."""
        dose1 = DoseInfo(value=500, unit="mg")
        dose2 = DoseInfo(value=510, unit="mg")  # Within 10% tolerance
        exact, fuzzy = compare_dose_info(dose1, dose2)
        assert exact is False
        assert fuzzy is True

    def test_compare_onset_time(self):
        """Test onset time comparison."""
        onset1 = OnsetTime(min_value=1, max_value=4, unit="weeks")
        onset2 = OnsetTime(min_value=1, max_value=4, unit="weeks")
        exact, fuzzy = compare_onset_time(onset1, onset2)
        assert exact is True

    def test_compare_risk_factors_match(self):
        """Test risk factor comparison."""
        rf1 = [RiskFactor(factor="alcohol")]
        rf2 = [RiskFactor(factor="alcohol")]
        exact, fuzzy = compare_risk_factors(rf1, rf2)
        assert exact is True

    def test_compare_risk_factors_different_order(self):
        """Test risk factors with different order but same content."""
        rf1 = [RiskFactor(factor="alcohol"), RiskFactor(factor="obesity")]
        rf2 = [RiskFactor(factor="obesity"), RiskFactor(factor="alcohol")]
        exact, fuzzy = compare_risk_factors(rf1, rf2)
        assert exact is True


class TestFieldAccuracy:
    """Tests for field accuracy calculation."""

    def test_calculate_field_accuracy_perfect(self):
        """Test accuracy calculation with perfect predictions."""
        predictions = [
            DrugExtraction(
                drug_name="Drug1",
                dili_likelihood_score=DILILikelihood.A,
            )
        ]
        ground_truth = [
            DrugExtraction(
                drug_name="Drug1",
                dili_likelihood_score=DILILikelihood.A,
            )
        ]

        metrics = calculate_field_accuracy(predictions, ground_truth)

        assert "dili_likelihood_score" in metrics
        assert metrics["dili_likelihood_score"].accuracy == 1.0

    def test_calculate_field_accuracy_mismatch(self):
        """Test accuracy calculation with mismatched predictions."""
        predictions = [
            DrugExtraction(
                drug_name="Drug1",
                dili_likelihood_score=DILILikelihood.A,
            )
        ]
        ground_truth = [
            DrugExtraction(
                drug_name="Drug1",
                dili_likelihood_score=DILILikelihood.B,
            )
        ]

        metrics = calculate_field_accuracy(predictions, ground_truth)

        assert metrics["dili_likelihood_score"].accuracy == 0.0

    def test_calculate_extraction_completeness(self):
        """Test completeness calculation."""
        extractions = [
            DrugExtraction(
                drug_name="Drug1",
                dili_likelihood_score=DILILikelihood.A,
            ),
            DrugExtraction(
                drug_name="Drug2",
                dili_likelihood_score=DILILikelihood.B,
            ),
        ]

        completeness = calculate_extraction_completeness(extractions)

        assert completeness["dili_likelihood_score"] == 1.0  # Both have it
        assert completeness["injury_pattern"] == 0.0  # Neither has it


class TestOverallMetrics:
    """Tests for overall metrics calculation."""

    def test_overall_metrics(self):
        """Test overall metrics calculation."""
        predictions = [
            DrugExtraction(
                drug_name="Drug1",
                dili_likelihood_score=DILILikelihood.A,
                injury_pattern=InjuryPattern.HEPATOCELLULAR,
            )
        ]
        ground_truth = [
            DrugExtraction(
                drug_name="Drug1",
                dili_likelihood_score=DILILikelihood.A,
                injury_pattern=InjuryPattern.HEPATOCELLULAR,
            )
        ]

        metrics = calculate_overall_metrics(predictions, ground_truth)

        assert metrics.overall_accuracy == 1.0
        assert metrics.total_drugs == 1


class TestGroundTruthManager:
    """Tests for ground truth management."""

    def test_manager_initialization(self, tmp_path):
        """Test initializing ground truth manager."""
        gt_path = tmp_path / "annotations.json"
        manager = GroundTruthManager(gt_path)
        assert len(manager) == 0

    def test_add_and_retrieve(self, tmp_path):
        """Test adding and retrieving ground truth."""
        gt_path = tmp_path / "annotations.json"
        manager = GroundTruthManager(gt_path)

        extraction = DrugExtraction(
            drug_name="TestDrug",
            dili_likelihood_score=DILILikelihood.A,
        )
        manager.add(extraction)

        retrieved = manager.get("TestDrug")
        assert retrieved is not None
        assert retrieved.dili_likelihood_score == DILILikelihood.A

    def test_case_insensitive_lookup(self, tmp_path):
        """Test case-insensitive drug name lookup."""
        gt_path = tmp_path / "annotations.json"
        manager = GroundTruthManager(gt_path)

        manager.add(DrugExtraction(drug_name="TestDrug"))

        assert manager.get("testdrug") is not None
        assert manager.get("TESTDRUG") is not None
