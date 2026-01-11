"""Ground truth management for evaluation.

Handles loading, saving, and managing ground truth annotations
for evaluating extraction quality.
"""

import json
from pathlib import Path
from typing import Optional

from ..models.schemas import (
    DILILikelihood,
    DoseInfo,
    DrugExtraction,
    InjuryPattern,
    OnsetTime,
    RegulatoryStatus,
    RiskFactor,
)
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class GroundTruthManager:
    """Manages ground truth annotations for evaluation."""

    def __init__(self, ground_truth_path: Optional[Path] = None):
        """Initialize ground truth manager.

        Args:
            ground_truth_path: Path to ground truth JSON file
        """
        self.ground_truth_path = ground_truth_path or Path("ground_truth/annotations.json")
        self._annotations: dict[str, DrugExtraction] = {}
        self._load()

    def _load(self) -> None:
        """Load ground truth from file."""
        if not self.ground_truth_path.exists():
            logger.warning(f"Ground truth file not found: {self.ground_truth_path}")
            return

        try:
            with open(self.ground_truth_path) as f:
                data = json.load(f)

            for drug_name, annotation in data.items():
                self._annotations[drug_name.lower()] = self._parse_annotation(
                    drug_name, annotation
                )

            logger.info(f"Loaded {len(self._annotations)} ground truth annotations")

        except Exception as e:
            logger.error(f"Failed to load ground truth: {e}")

    def _parse_annotation(self, drug_name: str, data: dict) -> DrugExtraction:
        """Parse a single annotation into DrugExtraction."""
        kwargs = {"drug_name": drug_name}

        # Parse DILI likelihood
        if dili := data.get("dili_likelihood_score"):
            if dili == "E*":
                kwargs["dili_likelihood_score"] = DILILikelihood.E_STAR
            else:
                try:
                    kwargs["dili_likelihood_score"] = DILILikelihood(dili)
                except ValueError:
                    pass

        # Parse injury pattern
        if pattern := data.get("injury_pattern"):
            try:
                kwargs["injury_pattern"] = InjuryPattern(pattern.lower())
            except ValueError:
                pass

        # Parse floats
        for field in [
            "fraction_patients_with_enzyme_elevation",
            "fraction_patients_with_dili",
            "peak_alt",
            "peak_alp",
            "r_ratio",
            "bilirubin_peak",
        ]:
            if (val := data.get(field)) is not None:
                try:
                    kwargs[field] = float(val)
                except (ValueError, TypeError):
                    pass

        # Parse boolean
        if (immune := data.get("is_immune_mediated")) is not None:
            kwargs["is_immune_mediated"] = bool(immune)

        # Parse regulatory status
        if status := data.get("regulatory_status"):
            try:
                kwargs["regulatory_status"] = RegulatoryStatus(status.lower())
            except ValueError:
                pass

        # Parse risk factors
        if risk_factors := data.get("risk_factors"):
            parsed_factors = []
            for rf in risk_factors:
                if isinstance(rf, dict) and "factor" in rf:
                    parsed_factors.append(
                        RiskFactor(factor=rf["factor"], supporting_quote=rf.get("supporting_quote"))
                    )
                elif isinstance(rf, str):
                    parsed_factors.append(RiskFactor(factor=rf))
            if parsed_factors:
                kwargs["risk_factors"] = parsed_factors

        # Parse doses
        for dose_field in ["safe_dose", "toxic_dose"]:
            if dose_data := data.get(dose_field):
                if isinstance(dose_data, dict) and "value" in dose_data and "unit" in dose_data:
                    try:
                        kwargs[dose_field] = DoseInfo(
                            value=float(dose_data["value"]),
                            unit=dose_data["unit"],
                            frequency=dose_data.get("frequency"),
                        )
                    except (ValueError, TypeError):
                        pass

        # Parse onset time
        if onset := data.get("onset_time"):
            if isinstance(onset, dict):
                try:
                    kwargs["onset_time"] = OnsetTime(
                        min_value=onset.get("min_value"),
                        max_value=onset.get("max_value"),
                        typical_value=onset.get("typical_value"),
                        unit=onset.get("unit", "days"),
                    )
                except ValueError:
                    pass

        return DrugExtraction(**kwargs)

    def get(self, drug_name: str) -> Optional[DrugExtraction]:
        """Get ground truth for a drug.

        Args:
            drug_name: Name of the drug

        Returns:
            DrugExtraction or None if not found
        """
        return self._annotations.get(drug_name.lower())

    def get_all(self) -> list[DrugExtraction]:
        """Get all ground truth annotations.

        Returns:
            List of all DrugExtraction annotations
        """
        return list(self._annotations.values())

    def get_drug_names(self) -> list[str]:
        """Get list of drugs with ground truth.

        Returns:
            List of drug names
        """
        return [a.drug_name for a in self._annotations.values()]

    def add(self, extraction: DrugExtraction) -> None:
        """Add or update a ground truth annotation.

        Args:
            extraction: Ground truth extraction to add
        """
        self._annotations[extraction.drug_name.lower()] = extraction

    def save(self) -> None:
        """Save ground truth to file."""
        self.ground_truth_path.parent.mkdir(parents=True, exist_ok=True)

        data = {}
        for drug_name, extraction in self._annotations.items():
            data[extraction.drug_name] = extraction.model_dump(
                mode="json",
                exclude_none=True,
                exclude={"drug_name"},
            )

        with open(self.ground_truth_path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved {len(data)} ground truth annotations to {self.ground_truth_path}")

    def __len__(self) -> int:
        return len(self._annotations)

    def __contains__(self, drug_name: str) -> bool:
        return drug_name.lower() in self._annotations
