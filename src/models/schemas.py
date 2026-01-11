"""Pydantic models for LiverTox data extraction.

This module defines all data models for the 15 fields to be extracted
from LiverTox XML documents, with proper validation and typing.
"""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class DILILikelihood(str, Enum):
    """Drug-Induced Liver Injury likelihood categories.

    A: Well-known cause of clinically apparent liver injury
    B: Highly likely cause of clinically apparent liver injury
    C: Probable cause of clinically apparent liver injury
    D: Possible cause of clinically apparent liver injury
    E: Unlikely cause of clinically apparent liver injury
    E_STAR: Suspected but unproven cause (E*)
    X: Insufficient data or contradictory evidence
    """
    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"
    E_STAR = "E*"
    X = "X"


class InjuryPattern(str, Enum):
    """Pattern of liver injury classification."""
    HEPATOCELLULAR = "hepatocellular"
    CHOLESTATIC = "cholestatic"
    MIXED = "mixed"
    INTRINSIC = "intrinsic"
    IDIOSYNCRATIC = "idiosyncratic"
    UNCLEAR = "unclear"


class RegulatoryStatus(str, Enum):
    """Drug regulatory approval status."""
    APPROVED = "approved"
    INVESTIGATIONAL = "investigational"
    WITHDRAWN = "withdrawn"
    UNREGULATED = "unregulated"


class RiskFactor(BaseModel):
    """A risk factor for drug-induced liver injury with supporting evidence."""

    factor: str = Field(
        ...,
        description="The identified risk factor (e.g., 'alcohol use', 'pre-existing liver disease')"
    )
    supporting_quote: Optional[str] = Field(
        default=None,
        description="Direct quote from the source document supporting this risk factor"
    )


class DoseInfo(BaseModel):
    """Information about drug dosage."""

    value: float = Field(..., description="Numeric dose value")
    unit: str = Field(..., description="Unit of measurement (e.g., 'mg', 'g', 'mg/kg')")
    frequency: Optional[str] = Field(
        default=None,
        description="Dosing frequency (e.g., 'daily', 'twice daily', 'once weekly')"
    )

    @field_validator("value")
    @classmethod
    def value_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Dose value must be positive")
        return v


class OnsetTime(BaseModel):
    """Time to onset of liver injury."""

    min_value: Optional[float] = Field(default=None, description="Minimum onset time")
    max_value: Optional[float] = Field(default=None, description="Maximum onset time")
    typical_value: Optional[float] = Field(default=None, description="Typical/median onset time")
    unit: str = Field(
        default="days",
        description="Time unit (e.g., 'days', 'weeks', 'months')"
    )

    @model_validator(mode="after")
    def at_least_one_value(self) -> "OnsetTime":
        if self.min_value is None and self.max_value is None and self.typical_value is None:
            raise ValueError("At least one of min_value, max_value, or typical_value must be provided")
        return self

    @model_validator(mode="after")
    def min_less_than_max(self) -> "OnsetTime":
        if self.min_value is not None and self.max_value is not None:
            if self.min_value > self.max_value:
                raise ValueError("min_value must be less than or equal to max_value")
        return self


class DrugExtraction(BaseModel):
    """Complete extraction of hepatotoxicity data for a drug.

    Contains all 15 fields specified in the extraction requirements.
    Only drug_name is required; all other fields are optional.
    """

    # Required field
    drug_name: str = Field(
        ...,
        description="Name of the drug, should match XML filename"
    )

    # DILI classification fields
    dili_likelihood_score: Optional[DILILikelihood] = Field(
        default=None,
        description="DILI likelihood category (A-E, E*, or X)"
    )

    injury_pattern: Optional[InjuryPattern] = Field(
        default=None,
        description="Pattern of liver injury"
    )

    # Epidemiological fields
    fraction_patients_with_enzyme_elevation: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Fraction of patients with liver enzyme elevation (0-1)"
    )

    fraction_patients_with_dili: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Fraction of patients developing DILI (0-1)"
    )

    # Risk and dosing fields
    risk_factors: Optional[list[RiskFactor]] = Field(
        default=None,
        description="List of identified risk factors with supporting quotes"
    )

    safe_dose: Optional[DoseInfo] = Field(
        default=None,
        description="Safe dose information"
    )

    toxic_dose: Optional[DoseInfo] = Field(
        default=None,
        description="Toxic dose information"
    )

    # Timing field
    onset_time: Optional[OnsetTime] = Field(
        default=None,
        description="Time to onset of liver injury"
    )

    # Laboratory value fields (in ULN - Upper Limit of Normal)
    peak_alt: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Peak ALT in multiples of ULN"
    )

    peak_alp: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Peak ALP in multiples of ULN"
    )

    r_ratio: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="R ratio (ALT/ALP) for injury pattern classification"
    )

    bilirubin_peak: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Peak bilirubin in multiples of ULN"
    )

    # Mechanism and status fields
    is_immune_mediated: Optional[bool] = Field(
        default=None,
        description="Whether the injury is immune-mediated"
    )

    regulatory_status: Optional[RegulatoryStatus] = Field(
        default=None,
        description="Drug regulatory approval status"
    )

    def get_completeness_score(self) -> float:
        """Calculate extraction completeness as fraction of non-null fields."""
        fields = [
            self.dili_likelihood_score,
            self.injury_pattern,
            self.fraction_patients_with_enzyme_elevation,
            self.fraction_patients_with_dili,
            self.risk_factors,
            self.safe_dose,
            self.toxic_dose,
            self.onset_time,
            self.peak_alt,
            self.peak_alp,
            self.r_ratio,
            self.bilirubin_peak,
            self.is_immune_mediated,
            self.regulatory_status,
        ]
        non_null = sum(1 for f in fields if f is not None)
        return non_null / len(fields)


class ExtractionConfidence(BaseModel):
    """Confidence scores for each extracted field."""

    drug_name: float = Field(default=1.0, ge=0.0, le=1.0)
    dili_likelihood_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    injury_pattern: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    fraction_patients_with_enzyme_elevation: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    fraction_patients_with_dili: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    risk_factors: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    safe_dose: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    toxic_dose: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    onset_time: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    peak_alt: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    peak_alp: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    r_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    bilirubin_peak: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    is_immune_mediated: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    regulatory_status: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    def get_average_confidence(self) -> float:
        """Calculate average confidence across all non-null scores."""
        scores = [
            self.drug_name,
            self.dili_likelihood_score,
            self.injury_pattern,
            self.fraction_patients_with_enzyme_elevation,
            self.fraction_patients_with_dili,
            self.risk_factors,
            self.safe_dose,
            self.toxic_dose,
            self.onset_time,
            self.peak_alt,
            self.peak_alp,
            self.r_ratio,
            self.bilirubin_peak,
            self.is_immune_mediated,
            self.regulatory_status,
        ]
        non_null = [s for s in scores if s is not None]
        return sum(non_null) / len(non_null) if non_null else 0.0


class ExtractionResult(BaseModel):
    """Complete result of an extraction including metadata."""

    extraction: DrugExtraction = Field(..., description="The extracted data")
    confidence: ExtractionConfidence = Field(
        default_factory=ExtractionConfidence,
        description="Confidence scores per field"
    )

    # Metadata
    model_name: str = Field(..., description="Name of the LLM model used")
    model_provider: str = Field(..., description="Provider (anthropic or openai)")
    source_file: str = Field(..., description="Path to source XML file")

    # Performance metrics
    latency_seconds: float = Field(..., ge=0.0, description="Extraction latency in seconds")
    input_tokens: int = Field(default=0, ge=0, description="Number of input tokens")
    output_tokens: int = Field(default=0, ge=0, description="Number of output tokens")

    # Timestamps
    extracted_at: datetime = Field(default_factory=datetime.utcnow)

    # Error tracking
    errors: list[str] = Field(default_factory=list, description="Any errors during extraction")
    warnings: list[str] = Field(default_factory=list, description="Any warnings during extraction")

    def get_cost_estimate(self) -> float:
        """Estimate API cost based on token usage.

        Uses approximate pricing (as of 2024):
        - Claude Sonnet: $3/$15 per 1M input/output tokens
        - GPT-4: $10/$30 per 1M input/output tokens
        """
        if self.model_provider == "anthropic":
            input_cost = self.input_tokens * 3.0 / 1_000_000
            output_cost = self.output_tokens * 15.0 / 1_000_000
        else:  # openai
            input_cost = self.input_tokens * 10.0 / 1_000_000
            output_cost = self.output_tokens * 30.0 / 1_000_000
        return input_cost + output_cost


class BatchExtractionResult(BaseModel):
    """Results from extracting multiple drugs."""

    results: list[ExtractionResult] = Field(default_factory=list)

    # Aggregate statistics
    total_drugs: int = Field(default=0)
    successful_extractions: int = Field(default=0)
    failed_extractions: int = Field(default=0)

    # Aggregate metrics
    total_latency_seconds: float = Field(default=0.0)
    total_input_tokens: int = Field(default=0)
    total_output_tokens: int = Field(default=0)

    # Timestamps
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    def add_result(self, result: ExtractionResult) -> None:
        """Add a result and update aggregate statistics."""
        self.results.append(result)
        self.total_drugs += 1
        if not result.errors:
            self.successful_extractions += 1
        else:
            self.failed_extractions += 1
        self.total_latency_seconds += result.latency_seconds
        self.total_input_tokens += result.input_tokens
        self.total_output_tokens += result.output_tokens

    def get_success_rate(self) -> float:
        """Calculate extraction success rate."""
        if self.total_drugs == 0:
            return 0.0
        return self.successful_extractions / self.total_drugs

    def get_total_cost_estimate(self) -> float:
        """Calculate total estimated API cost."""
        return sum(r.get_cost_estimate() for r in self.results)

    def get_average_latency(self) -> float:
        """Calculate average latency per extraction."""
        if self.total_drugs == 0:
            return 0.0
        return self.total_latency_seconds / self.total_drugs

    def get_average_completeness(self) -> float:
        """Calculate average extraction completeness."""
        if not self.results:
            return 0.0
        return sum(r.extraction.get_completeness_score() for r in self.results) / len(self.results)
