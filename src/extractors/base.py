"""Base extractor interface for LLM-based data extraction.

Defines the abstract interface and common utilities for all extractors.
"""

import hashlib
import json
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..models.schemas import (
    DILILikelihood,
    DoseInfo,
    DrugExtraction,
    ExtractionConfidence,
    ExtractionResult,
    InjuryPattern,
    OnsetTime,
    RegulatoryStatus,
    RiskFactor,
)
from ..parsers.xml_parser import ParsedDocument
from ..utils.config import Config, ModelConfig
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


# System prompt for hepatotoxicity extraction
SYSTEM_PROMPT = """You are a medical data extraction expert specializing in drug-induced liver injury (DILI) and hepatotoxicity. Your task is to extract structured information from clinical documents about drugs and their hepatotoxic effects.

## Key Definitions

- **DILI (Drug-Induced Liver Injury)**: Liver damage caused by medications
- **ULN (Upper Limit of Normal)**: The upper boundary of normal lab values; elevations are expressed as multiples of ULN
- **ALT (Alanine Aminotransferase)**: Liver enzyme; elevation indicates hepatocellular injury
- **ALP (Alkaline Phosphatase)**: Liver enzyme; elevation indicates cholestatic injury
- **R Ratio**: (ALT/ULN) / (ALP/ULN) - used to classify injury pattern:
  - R > 5: Hepatocellular
  - R < 2: Cholestatic
  - R 2-5: Mixed

## DILI Likelihood Categories

- **A**: Well-known cause of clinically apparent liver injury (>50 published cases)
- **B**: Highly likely cause (multiple convincing case reports)
- **C**: Probable cause (some case reports, possible confounders)
- **D**: Possible cause (few reports, significant confounders)
- **E**: Unlikely cause (possible but unproven)
- **E***: Suspected but unproven cause
- **X**: Insufficient data or contradictory evidence

## Extraction Guidelines

1. Extract ONLY information explicitly stated in the document
2. Do NOT infer or hallucinate data not present in the source
3. For numeric values, preserve the original units when possible
4. For fractions/percentages, convert to decimal (0-1 range)
5. Provide confidence scores (0-1) based on:
   - Clarity of the information in the source
   - Specificity of the data
   - Presence of supporting evidence
6. If information is ambiguous or uncertain, use lower confidence
7. If information is not found, set the field to null

## Output Format

Return a JSON object with the extracted data and confidence scores. Use null for fields where information is not available."""


EXTRACTION_PROMPT_TEMPLATE = """Extract structured hepatotoxicity data from the following drug document.

## Drug: {drug_name}

## Document Content:
{content}

## Required Output Schema:

```json
{{
  "extraction": {{
    "drug_name": "string (required)",
    "dili_likelihood_score": "A|B|C|D|E|E*|X or null",
    "injury_pattern": "hepatocellular|cholestatic|mixed|intrinsic|idiosyncratic|unclear or null",
    "fraction_patients_with_enzyme_elevation": "float 0-1 or null",
    "fraction_patients_with_dili": "float 0-1 or null",
    "risk_factors": [
      {{"factor": "string", "supporting_quote": "string or null"}}
    ] or null,
    "safe_dose": {{"value": float, "unit": "string", "frequency": "string or null"}} or null,
    "toxic_dose": {{"value": float, "unit": "string", "frequency": "string or null"}} or null,
    "onset_time": {{
      "min_value": float or null,
      "max_value": float or null,
      "typical_value": float or null,
      "unit": "days|weeks|months"
    }} or null,
    "peak_alt": "float (ULN multiples) or null",
    "peak_alp": "float (ULN multiples) or null",
    "r_ratio": "float or null",
    "bilirubin_peak": "float (ULN multiples) or null",
    "is_immune_mediated": "boolean or null",
    "regulatory_status": "approved|investigational|withdrawn|unregulated or null"
  }},
  "confidence": {{
    "drug_name": 1.0,
    "dili_likelihood_score": "float 0-1 or null",
    "injury_pattern": "float 0-1 or null",
    ... (confidence for each field)
  }}
}}
```

Important:
- The drug_name should match: {drug_name}
- Look carefully in the Hepatotoxicity section for the likelihood score (usually stated as "Likelihood score: X")
- Extract numeric values as numbers, not strings
- For lab values, convert to ULN multiples if possible
- Return valid JSON only, no additional text"""


class BaseExtractor(ABC):
    """Abstract base class for LLM-based extractors."""

    def __init__(self, config: Config, model_config: Optional[ModelConfig] = None):
        """Initialize the extractor.

        Args:
            config: Main configuration
            model_config: Optional model-specific configuration
        """
        self.config = config
        self.model_config = model_config or config.get_model_config(self.provider)
        self._cache: dict[str, ExtractionResult] = {}

        # Load cache from disk if enabled
        if config.enable_caching:
            self._load_cache()

    @property
    @abstractmethod
    def provider(self) -> str:
        """Return the provider name ('anthropic' or 'openai')."""
        pass

    @abstractmethod
    def _call_api(self, messages: list[dict[str, str]]) -> tuple[str, int, int]:
        """Make the actual API call.

        Args:
            messages: List of message dicts with 'role' and 'content'

        Returns:
            Tuple of (response_text, input_tokens, output_tokens)
        """
        pass

    def extract(self, document: ParsedDocument) -> ExtractionResult:
        """Extract structured data from a parsed document.

        Args:
            document: Parsed LiverTox document

        Returns:
            ExtractionResult with extracted data and metadata
        """
        # Check cache first
        cache_key = self._get_cache_key(document)
        if self.config.enable_caching and cache_key in self._cache:
            logger.info(f"Cache hit for {document.drug_name}")
            return self._cache[cache_key]

        # Prepare context
        context = document.get_extraction_context(self.config.max_context_chars)

        # Build messages
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": EXTRACTION_PROMPT_TEMPLATE.format(
                    drug_name=document.drug_name,
                    content=context,
                ),
            },
        ]

        # Call API with timing
        start_time = time.time()
        try:
            response_text, input_tokens, output_tokens = self._call_api_with_retry(messages)
            latency = time.time() - start_time

            # Parse response
            extraction, confidence, errors, warnings = self._parse_response(
                response_text, document.drug_name
            )

            result = ExtractionResult(
                extraction=extraction,
                confidence=confidence,
                model_name=self.model_config.name,
                model_provider=self.provider,
                source_file=document.file_path,
                latency_seconds=latency,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                errors=errors,
                warnings=warnings,
            )

            logger.info(
                f"Extracted {document.drug_name}",
                extra={
                    "drug_name": document.drug_name,
                    "model": self.model_config.name,
                    "latency": latency,
                    "tokens": input_tokens + output_tokens,
                },
            )

        except Exception as e:
            latency = time.time() - start_time
            logger.error(f"Extraction failed for {document.drug_name}: {e}")

            # Return minimal result with error
            result = ExtractionResult(
                extraction=DrugExtraction(drug_name=document.drug_name),
                confidence=ExtractionConfidence(),
                model_name=self.model_config.name,
                model_provider=self.provider,
                source_file=document.file_path,
                latency_seconds=latency,
                errors=[str(e)],
            )

        # Cache result
        if self.config.enable_caching:
            self._cache[cache_key] = result
            self._save_cache()

        return result

    @retry(
        retry=retry_if_exception_type((TimeoutError, ConnectionError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    def _call_api_with_retry(self, messages: list[dict[str, str]]) -> tuple[str, int, int]:
        """Call API with retry logic."""
        return self._call_api(messages)

    def _parse_response(
        self, response_text: str, drug_name: str
    ) -> tuple[DrugExtraction, ExtractionConfidence, list[str], list[str]]:
        """Parse LLM response into structured data.

        Args:
            response_text: Raw response from LLM
            drug_name: Expected drug name

        Returns:
            Tuple of (extraction, confidence, errors, warnings)
        """
        errors = []
        warnings = []

        # Extract JSON from response
        json_str = self._extract_json(response_text)

        if not json_str:
            errors.append("Failed to extract JSON from response")
            return (
                DrugExtraction(drug_name=drug_name),
                ExtractionConfidence(),
                errors,
                warnings,
            )

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            errors.append(f"JSON parse error: {e}")
            return (
                DrugExtraction(drug_name=drug_name),
                ExtractionConfidence(),
                errors,
                warnings,
            )

        # Parse extraction data
        extraction_data = data.get("extraction", data)
        confidence_data = data.get("confidence", {})

        # Build extraction object
        extraction = self._build_extraction(extraction_data, drug_name, warnings)

        # Build confidence object
        confidence = self._build_confidence(confidence_data)

        return extraction, confidence, errors, warnings

    def _extract_json(self, text: str) -> Optional[str]:
        """Extract JSON object from text, handling code blocks."""
        # Try to find JSON in code blocks first
        code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if code_block_match:
            return code_block_match.group(1)

        # Try to find raw JSON object
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            return json_match.group(0)

        return None

    def _build_extraction(
        self, data: dict[str, Any], drug_name: str, warnings: list[str]
    ) -> DrugExtraction:
        """Build DrugExtraction from parsed data."""
        extraction_dict: dict[str, Any] = {"drug_name": drug_name}

        # DILI likelihood score
        if dili := data.get("dili_likelihood_score"):
            try:
                # Handle "E*" notation
                if dili == "E*":
                    extraction_dict["dili_likelihood_score"] = DILILikelihood.E_STAR
                else:
                    extraction_dict["dili_likelihood_score"] = DILILikelihood(dili)
            except ValueError:
                warnings.append(f"Invalid DILI likelihood score: {dili}")

        # Injury pattern
        if pattern := data.get("injury_pattern"):
            try:
                extraction_dict["injury_pattern"] = InjuryPattern(pattern.lower())
            except ValueError:
                warnings.append(f"Invalid injury pattern: {pattern}")

        # Numeric fractions
        for field in ["fraction_patients_with_enzyme_elevation", "fraction_patients_with_dili"]:
            if (val := data.get(field)) is not None:
                try:
                    extraction_dict[field] = float(val)
                except (ValueError, TypeError):
                    warnings.append(f"Invalid {field}: {val}")

        # Risk factors
        if risk_factors := data.get("risk_factors"):
            if isinstance(risk_factors, list):
                parsed_factors = []
                for rf in risk_factors:
                    if isinstance(rf, dict) and "factor" in rf:
                        parsed_factors.append(
                            RiskFactor(
                                factor=rf["factor"],
                                supporting_quote=rf.get("supporting_quote"),
                            )
                        )
                if parsed_factors:
                    extraction_dict["risk_factors"] = parsed_factors

        # Dose info (safe and toxic)
        for dose_field in ["safe_dose", "toxic_dose"]:
            if dose_data := data.get(dose_field):
                if isinstance(dose_data, dict) and "value" in dose_data and "unit" in dose_data:
                    try:
                        extraction_dict[dose_field] = DoseInfo(
                            value=float(dose_data["value"]),
                            unit=dose_data["unit"],
                            frequency=dose_data.get("frequency"),
                        )
                    except (ValueError, TypeError) as e:
                        warnings.append(f"Invalid {dose_field}: {e}")

        # Onset time
        if onset := data.get("onset_time"):
            if isinstance(onset, dict):
                try:
                    extraction_dict["onset_time"] = OnsetTime(
                        min_value=onset.get("min_value"),
                        max_value=onset.get("max_value"),
                        typical_value=onset.get("typical_value"),
                        unit=onset.get("unit", "days"),
                    )
                except ValueError as e:
                    warnings.append(f"Invalid onset_time: {e}")

        # Lab values (ULN multiples)
        for lab_field in ["peak_alt", "peak_alp", "r_ratio", "bilirubin_peak"]:
            if (val := data.get(lab_field)) is not None:
                try:
                    extraction_dict[lab_field] = float(val)
                except (ValueError, TypeError):
                    warnings.append(f"Invalid {lab_field}: {val}")

        # Boolean field
        if (immune := data.get("is_immune_mediated")) is not None:
            if isinstance(immune, bool):
                extraction_dict["is_immune_mediated"] = immune
            elif isinstance(immune, str):
                extraction_dict["is_immune_mediated"] = immune.lower() in ("true", "yes", "1")

        # Regulatory status
        if status := data.get("regulatory_status"):
            try:
                extraction_dict["regulatory_status"] = RegulatoryStatus(status.lower())
            except ValueError:
                warnings.append(f"Invalid regulatory status: {status}")

        return DrugExtraction(**extraction_dict)

    def _build_confidence(self, data: dict[str, Any]) -> ExtractionConfidence:
        """Build ExtractionConfidence from parsed data."""
        confidence_dict = {}

        for field in [
            "drug_name",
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
        ]:
            if (val := data.get(field)) is not None:
                try:
                    confidence_dict[field] = float(val)
                except (ValueError, TypeError):
                    pass

        return ExtractionConfidence(**confidence_dict)

    def _get_cache_key(self, document: ParsedDocument) -> str:
        """Generate cache key for a document."""
        content_hash = hashlib.sha256(
            document.get_extraction_context().encode()
        ).hexdigest()[:16]
        return f"{self.provider}_{self.model_config.name}_{document.drug_name}_{content_hash}"

    def _get_cache_path(self) -> Path:
        """Get path to cache file."""
        return self.config.cache_dir / f"{self.provider}_cache.json"

    def _load_cache(self) -> None:
        """Load cache from disk."""
        cache_path = self._get_cache_path()
        if cache_path.exists():
            try:
                with open(cache_path) as f:
                    cache_data = json.load(f)
                    for key, value in cache_data.items():
                        self._cache[key] = ExtractionResult.model_validate(value)
                logger.debug(f"Loaded {len(self._cache)} items from cache")
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")

    def _save_cache(self) -> None:
        """Save cache to disk."""
        cache_path = self._get_cache_path()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            cache_data = {k: v.model_dump(mode="json") for k, v in self._cache.items()}
            with open(cache_path, "w") as f:
                json.dump(cache_data, f)
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")

    def clear_cache(self) -> None:
        """Clear the extraction cache."""
        self._cache.clear()
        cache_path = self._get_cache_path()
        if cache_path.exists():
            cache_path.unlink()
