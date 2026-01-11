"""Tests for Pydantic schemas."""

import pytest
from datetime import datetime

from src.models.schemas import (
    DILILikelihood,
    DoseInfo,
    DrugExtraction,
    ExtractionConfidence,
    ExtractionResult,
    InjuryPattern,
    OnsetTime,
    RegulatoryStatus,
    RiskFactor,
    BatchExtractionResult,
)


class TestEnums:
    """Tests for enum types."""

    def test_dili_likelihood_values(self):
        """Test all DILI likelihood values are valid."""
        assert DILILikelihood.A.value == "A"
        assert DILILikelihood.B.value == "B"
        assert DILILikelihood.C.value == "C"
        assert DILILikelihood.D.value == "D"
        assert DILILikelihood.E.value == "E"
        assert DILILikelihood.E_STAR.value == "E*"
        assert DILILikelihood.X.value == "X"

    def test_injury_pattern_values(self):
        """Test all injury pattern values."""
        assert InjuryPattern.HEPATOCELLULAR.value == "hepatocellular"
        assert InjuryPattern.CHOLESTATIC.value == "cholestatic"
        assert InjuryPattern.MIXED.value == "mixed"

    def test_regulatory_status_values(self):
        """Test all regulatory status values."""
        assert RegulatoryStatus.APPROVED.value == "approved"
        assert RegulatoryStatus.WITHDRAWN.value == "withdrawn"


class TestRiskFactor:
    """Tests for RiskFactor model."""

    def test_create_with_quote(self):
        """Test creating risk factor with supporting quote."""
        rf = RiskFactor(
            factor="alcohol use",
            supporting_quote="Chronic alcohol use increases risk"
        )
        assert rf.factor == "alcohol use"
        assert rf.supporting_quote == "Chronic alcohol use increases risk"

    def test_create_without_quote(self):
        """Test creating risk factor without quote."""
        rf = RiskFactor(factor="obesity")
        assert rf.factor == "obesity"
        assert rf.supporting_quote is None


class TestDoseInfo:
    """Tests for DoseInfo model."""

    def test_create_valid_dose(self):
        """Test creating valid dose info."""
        dose = DoseInfo(value=500, unit="mg", frequency="daily")
        assert dose.value == 500
        assert dose.unit == "mg"
        assert dose.frequency == "daily"

    def test_dose_requires_positive_value(self):
        """Test that dose value must be positive."""
        with pytest.raises(ValueError):
            DoseInfo(value=0, unit="mg")

        with pytest.raises(ValueError):
            DoseInfo(value=-100, unit="mg")


class TestOnsetTime:
    """Tests for OnsetTime model."""

    def test_create_with_range(self):
        """Test creating onset time with min/max range."""
        onset = OnsetTime(min_value=1, max_value=4, unit="weeks")
        assert onset.min_value == 1
        assert onset.max_value == 4
        assert onset.unit == "weeks"

    def test_create_with_typical(self):
        """Test creating onset time with typical value."""
        onset = OnsetTime(typical_value=7, unit="days")
        assert onset.typical_value == 7

    def test_requires_at_least_one_value(self):
        """Test that at least one value must be provided."""
        with pytest.raises(ValueError):
            OnsetTime(unit="days")

    def test_min_less_than_max(self):
        """Test that min must be less than max."""
        with pytest.raises(ValueError):
            OnsetTime(min_value=10, max_value=5, unit="days")


class TestDrugExtraction:
    """Tests for DrugExtraction model."""

    def test_minimal_extraction(self):
        """Test creating minimal extraction with just drug name."""
        ext = DrugExtraction(drug_name="Acetaminophen")
        assert ext.drug_name == "Acetaminophen"
        assert ext.dili_likelihood_score is None

    def test_full_extraction(self):
        """Test creating extraction with all fields."""
        ext = DrugExtraction(
            drug_name="Acetaminophen",
            dili_likelihood_score=DILILikelihood.A,
            injury_pattern=InjuryPattern.HEPATOCELLULAR,
            fraction_patients_with_enzyme_elevation=0.39,
            is_immune_mediated=False,
            regulatory_status=RegulatoryStatus.APPROVED,
        )
        assert ext.drug_name == "Acetaminophen"
        assert ext.dili_likelihood_score == DILILikelihood.A
        assert ext.fraction_patients_with_enzyme_elevation == 0.39

    def test_completeness_score(self):
        """Test completeness score calculation."""
        # Minimal extraction
        ext1 = DrugExtraction(drug_name="Test")
        assert ext1.get_completeness_score() == 0.0

        # Partial extraction
        ext2 = DrugExtraction(
            drug_name="Test",
            dili_likelihood_score=DILILikelihood.A,
            injury_pattern=InjuryPattern.HEPATOCELLULAR,
        )
        assert ext2.get_completeness_score() > 0.0

    def test_fraction_validation(self):
        """Test that fractions must be between 0 and 1."""
        with pytest.raises(ValueError):
            DrugExtraction(
                drug_name="Test",
                fraction_patients_with_enzyme_elevation=1.5
            )


class TestExtractionResult:
    """Tests for ExtractionResult model."""

    def test_create_result(self):
        """Test creating extraction result with metadata."""
        result = ExtractionResult(
            extraction=DrugExtraction(drug_name="Test"),
            model_name="claude-sonnet-4-20250514",
            model_provider="anthropic",
            source_file="test.xml",
            latency_seconds=2.5,
            input_tokens=1000,
            output_tokens=500,
        )
        assert result.extraction.drug_name == "Test"
        assert result.model_provider == "anthropic"
        assert result.latency_seconds == 2.5

    def test_cost_estimate(self):
        """Test cost estimation."""
        result = ExtractionResult(
            extraction=DrugExtraction(drug_name="Test"),
            model_name="claude-sonnet-4-20250514",
            model_provider="anthropic",
            source_file="test.xml",
            latency_seconds=2.5,
            input_tokens=1000000,  # 1M tokens
            output_tokens=100000,  # 100K tokens
        )
        cost = result.get_cost_estimate()
        assert cost > 0


class TestBatchExtractionResult:
    """Tests for BatchExtractionResult model."""

    def test_add_results(self):
        """Test adding results to batch."""
        batch = BatchExtractionResult()

        result1 = ExtractionResult(
            extraction=DrugExtraction(drug_name="Drug1"),
            model_name="test",
            model_provider="anthropic",
            source_file="test1.xml",
            latency_seconds=1.0,
        )
        batch.add_result(result1)

        assert batch.total_drugs == 1
        assert batch.successful_extractions == 1
        assert len(batch.results) == 1

    def test_success_rate(self):
        """Test success rate calculation."""
        batch = BatchExtractionResult()

        # Add successful result
        batch.add_result(ExtractionResult(
            extraction=DrugExtraction(drug_name="Drug1"),
            model_name="test",
            model_provider="anthropic",
            source_file="test1.xml",
            latency_seconds=1.0,
        ))

        # Add failed result
        batch.add_result(ExtractionResult(
            extraction=DrugExtraction(drug_name="Drug2"),
            model_name="test",
            model_provider="anthropic",
            source_file="test2.xml",
            latency_seconds=1.0,
            errors=["Test error"],
        ))

        assert batch.get_success_rate() == 0.5
