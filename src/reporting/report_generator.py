"""Report generator for extraction results.

Generates comprehensive Markdown and HTML reports with:
- Executive summary
- Per-field extraction statistics
- Evaluation metrics breakdown
- Error analysis
- Sample extractions
- Cost analysis
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..evaluation.evaluator import EvaluationResult
from ..models.schemas import BatchExtractionResult, ExtractionResult
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class ReportGenerator:
    """Generates comprehensive reports from extraction results."""

    def __init__(self, output_dir: Path):
        """Initialize report generator.

        Args:
            output_dir: Directory for output files
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_report(
        self,
        batch_result: BatchExtractionResult,
        evaluation: Optional[EvaluationResult] = None,
        provider: str = "anthropic",
    ) -> Path:
        """Generate a comprehensive Markdown report.

        Args:
            batch_result: Batch extraction results
            evaluation: Optional evaluation results
            provider: Provider name for labeling

        Returns:
            Path to generated report file
        """
        report_path = self.output_dir / f"report_{provider}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"

        sections = [
            self._generate_header(provider),
            self._generate_executive_summary(batch_result, evaluation),
            self._generate_extraction_statistics(batch_result),
            self._generate_field_completeness(batch_result),
        ]

        if evaluation:
            sections.extend([
                self._generate_evaluation_metrics(evaluation),
                self._generate_error_analysis(evaluation),
            ])

        sections.extend([
            self._generate_sample_extractions(batch_result),
            self._generate_cost_analysis(batch_result),
            self._generate_footer(),
        ])

        report_content = "\n\n".join(sections)

        with open(report_path, "w") as f:
            f.write(report_content)

        logger.info(f"Generated report: {report_path}")
        return report_path

    def _generate_header(self, provider: str) -> str:
        """Generate report header."""
        return f"""# LiverTox Extraction Report

**Provider:** {provider.upper()}
**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---"""

    def _generate_executive_summary(
        self, batch_result: BatchExtractionResult, evaluation: Optional[EvaluationResult]
    ) -> str:
        """Generate executive summary section."""
        lines = [
            "## Executive Summary",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Total Drugs Processed | {batch_result.total_drugs} |",
            f"| Successful Extractions | {batch_result.successful_extractions} |",
            f"| Failed Extractions | {batch_result.failed_extractions} |",
            f"| Success Rate | {batch_result.get_success_rate():.1%} |",
            f"| Average Completeness | {batch_result.get_average_completeness():.1%} |",
            f"| Total Latency | {batch_result.total_latency_seconds:.1f}s |",
            f"| Average Latency | {batch_result.get_average_latency():.2f}s per drug |",
            f"| Estimated Cost | ${batch_result.get_total_cost_estimate():.4f} |",
        ]

        if evaluation:
            lines.extend([
                f"| Overall Accuracy | {evaluation.overall_metrics.overall_accuracy:.1%} |",
                f"| Average F1 Score | {evaluation.overall_metrics.average_f1:.3f} |",
            ])

        return "\n".join(lines)

    def _generate_extraction_statistics(self, batch_result: BatchExtractionResult) -> str:
        """Generate extraction statistics section."""
        lines = [
            "## Extraction Statistics",
            "",
            "### DILI Likelihood Distribution",
            "",
        ]

        # Count DILI scores
        dili_counts = {}
        for result in batch_result.results:
            score = result.extraction.dili_likelihood_score
            if score:
                dili_counts[score.value] = dili_counts.get(score.value, 0) + 1
            else:
                dili_counts["Not Extracted"] = dili_counts.get("Not Extracted", 0) + 1

        lines.append("| Score | Count |")
        lines.append("|-------|-------|")
        for score in ["A", "B", "C", "D", "E", "E*", "X", "Not Extracted"]:
            if score in dili_counts:
                lines.append(f"| {score} | {dili_counts[score]} |")

        # Count injury patterns
        lines.extend([
            "",
            "### Injury Pattern Distribution",
            "",
            "| Pattern | Count |",
            "|---------|-------|",
        ])

        pattern_counts = {}
        for result in batch_result.results:
            pattern = result.extraction.injury_pattern
            if pattern:
                pattern_counts[pattern.value] = pattern_counts.get(pattern.value, 0) + 1
            else:
                pattern_counts["Not Extracted"] = pattern_counts.get("Not Extracted", 0) + 1

        for pattern, count in sorted(pattern_counts.items(), key=lambda x: -x[1]):
            lines.append(f"| {pattern} | {count} |")

        return "\n".join(lines)

    def _generate_field_completeness(self, batch_result: BatchExtractionResult) -> str:
        """Generate field completeness section."""
        lines = [
            "## Field Completeness",
            "",
            "| Field | Extracted | Completeness |",
            "|-------|-----------|--------------|",
        ]

        fields = [
            ("drug_name", "Drug Name"),
            ("dili_likelihood_score", "DILI Likelihood Score"),
            ("injury_pattern", "Injury Pattern"),
            ("fraction_patients_with_enzyme_elevation", "Enzyme Elevation Fraction"),
            ("fraction_patients_with_dili", "DILI Fraction"),
            ("risk_factors", "Risk Factors"),
            ("safe_dose", "Safe Dose"),
            ("toxic_dose", "Toxic Dose"),
            ("onset_time", "Onset Time"),
            ("peak_alt", "Peak ALT"),
            ("peak_alp", "Peak ALP"),
            ("r_ratio", "R Ratio"),
            ("bilirubin_peak", "Bilirubin Peak"),
            ("is_immune_mediated", "Immune Mediated"),
            ("regulatory_status", "Regulatory Status"),
        ]

        total = len(batch_result.results) if batch_result.results else 1

        for field_name, display_name in fields:
            count = sum(
                1 for r in batch_result.results
                if getattr(r.extraction, field_name) is not None
            )
            completeness = count / total
            lines.append(f"| {display_name} | {count}/{total} | {completeness:.1%} |")

        return "\n".join(lines)

    def _generate_evaluation_metrics(self, evaluation: EvaluationResult) -> str:
        """Generate evaluation metrics section."""
        lines = [
            "## Evaluation Metrics",
            "",
            "### Per-Field Accuracy",
            "",
            "| Field | Accuracy | F1 Score | Precision | Recall |",
            "|-------|----------|----------|-----------|--------|",
        ]

        for field_name, metrics in evaluation.overall_metrics.field_metrics.items():
            if metrics.total_comparisons > 0:
                lines.append(
                    f"| {field_name} | {metrics.accuracy:.1%} | {metrics.f1:.3f} | "
                    f"{metrics.precision:.3f} | {metrics.recall:.3f} |"
                )

        return "\n".join(lines)

    def _generate_error_analysis(self, evaluation: EvaluationResult) -> str:
        """Generate error analysis section."""
        lines = [
            "## Error Analysis",
            "",
        ]

        if not evaluation.error_samples:
            lines.append("No errors found in evaluated samples.")
            return "\n".join(lines)

        lines.extend([
            "### Sample Errors",
            "",
            "| Drug | Field | Predicted | Ground Truth | Confidence |",
            "|------|-------|-----------|--------------|------------|",
        ])

        for error in evaluation.error_samples[:10]:
            lines.append(
                f"| {error['drug_name']} | {error['field']} | "
                f"{error['predicted']} | {error['ground_truth']} | "
                f"{error.get('confidence', 'N/A')} |"
            )

        return "\n".join(lines)

    def _generate_sample_extractions(self, batch_result: BatchExtractionResult) -> str:
        """Generate sample extractions section."""
        lines = [
            "## Sample Extractions",
            "",
        ]

        # Show first 5 successful extractions
        samples = [r for r in batch_result.results if not r.errors][:5]

        for result in samples:
            ext = result.extraction
            lines.extend([
                f"### {ext.drug_name}",
                "",
                f"- **DILI Likelihood:** {ext.dili_likelihood_score.value if ext.dili_likelihood_score else 'N/A'}",
                f"- **Injury Pattern:** {ext.injury_pattern.value if ext.injury_pattern else 'N/A'}",
                f"- **Immune Mediated:** {ext.is_immune_mediated if ext.is_immune_mediated is not None else 'N/A'}",
                f"- **Regulatory Status:** {ext.regulatory_status.value if ext.regulatory_status else 'N/A'}",
            ])

            if ext.risk_factors:
                lines.append(f"- **Risk Factors:** {', '.join(rf.factor for rf in ext.risk_factors)}")

            if ext.onset_time:
                onset = ext.onset_time
                onset_str = []
                if onset.min_value is not None:
                    onset_str.append(f"min: {onset.min_value}")
                if onset.max_value is not None:
                    onset_str.append(f"max: {onset.max_value}")
                if onset.typical_value is not None:
                    onset_str.append(f"typical: {onset.typical_value}")
                lines.append(f"- **Onset Time:** {', '.join(onset_str)} {onset.unit}")

            lines.extend([
                f"- **Confidence:** {result.confidence.get_average_confidence():.2f}",
                f"- **Latency:** {result.latency_seconds:.2f}s",
                "",
            ])

        return "\n".join(lines)

    def _generate_cost_analysis(self, batch_result: BatchExtractionResult) -> str:
        """Generate cost analysis section."""
        total_cost = batch_result.get_total_cost_estimate()
        avg_cost = total_cost / batch_result.total_drugs if batch_result.total_drugs > 0 else 0

        lines = [
            "## Cost Analysis",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total Input Tokens | {batch_result.total_input_tokens:,} |",
            f"| Total Output Tokens | {batch_result.total_output_tokens:,} |",
            f"| Estimated Total Cost | ${total_cost:.4f} |",
            f"| Average Cost per Drug | ${avg_cost:.6f} |",
            "",
            "### Cost Projection",
            "",
            f"- Cost for 100 drugs: **${avg_cost * 100:.4f}**",
            f"- Cost for 1,000 drugs: **${avg_cost * 1000:.4f}**",
            f"- Cost for 10,000 drugs: **${avg_cost * 10000:.4f}**",
        ]

        return "\n".join(lines)

    def _generate_footer(self) -> str:
        """Generate report footer."""
        return """---

## Appendix

### Methodology

This report was generated by the LiverTox Data Extraction Pipeline, which uses Large Language Models (LLMs) to extract structured hepatotoxicity information from clinical documents.

### Definitions

- **DILI**: Drug-Induced Liver Injury
- **ULN**: Upper Limit of Normal
- **ALT/AST**: Liver enzymes (aminotransferases)
- **ALP**: Alkaline Phosphatase
- **R Ratio**: (ALT/ULN) / (ALP/ULN), used to classify injury pattern

### DILI Likelihood Categories

| Category | Description |
|----------|-------------|
| A | Well-known cause of clinically apparent liver injury |
| B | Highly likely cause of clinically apparent liver injury |
| C | Probable cause of clinically apparent liver injury |
| D | Possible cause of clinically apparent liver injury |
| E | Unlikely cause of clinically apparent liver injury |
| E* | Suspected but unproven cause |
| X | Insufficient data or contradictory evidence |

---

*Generated by LiverTox Extraction Pipeline v0.1.0*"""

    def export_json(self, batch_result: BatchExtractionResult, filename: str = "results.json") -> Path:
        """Export results to JSON.

        Args:
            batch_result: Batch extraction results
            filename: Output filename

        Returns:
            Path to exported file
        """
        output_path = self.output_dir / filename

        with open(output_path, "w") as f:
            json.dump(batch_result.model_dump(mode="json"), f, indent=2, default=str)

        logger.info(f"Exported JSON: {output_path}")
        return output_path

    def export_csv(self, batch_result: BatchExtractionResult, filename: str = "results.csv") -> Path:
        """Export results to CSV for spreadsheet analysis.

        Args:
            batch_result: Batch extraction results
            filename: Output filename

        Returns:
            Path to exported file
        """
        output_path = self.output_dir / filename

        # Build CSV rows
        headers = [
            "drug_name",
            "dili_likelihood_score",
            "injury_pattern",
            "fraction_enzyme_elevation",
            "fraction_dili",
            "is_immune_mediated",
            "regulatory_status",
            "peak_alt",
            "peak_alp",
            "r_ratio",
            "bilirubin_peak",
            "num_risk_factors",
            "has_onset_time",
            "has_safe_dose",
            "has_toxic_dose",
            "confidence_avg",
            "latency_seconds",
            "input_tokens",
            "output_tokens",
            "errors",
        ]

        rows = []
        for result in batch_result.results:
            ext = result.extraction
            row = [
                ext.drug_name,
                ext.dili_likelihood_score.value if ext.dili_likelihood_score else "",
                ext.injury_pattern.value if ext.injury_pattern else "",
                ext.fraction_patients_with_enzyme_elevation or "",
                ext.fraction_patients_with_dili or "",
                ext.is_immune_mediated if ext.is_immune_mediated is not None else "",
                ext.regulatory_status.value if ext.regulatory_status else "",
                ext.peak_alt or "",
                ext.peak_alp or "",
                ext.r_ratio or "",
                ext.bilirubin_peak or "",
                len(ext.risk_factors) if ext.risk_factors else 0,
                1 if ext.onset_time else 0,
                1 if ext.safe_dose else 0,
                1 if ext.toxic_dose else 0,
                f"{result.confidence.get_average_confidence():.3f}",
                f"{result.latency_seconds:.2f}",
                result.input_tokens,
                result.output_tokens,
                "; ".join(result.errors) if result.errors else "",
            ]
            rows.append(row)

        # Write CSV
        with open(output_path, "w") as f:
            f.write(",".join(headers) + "\n")
            for row in rows:
                f.write(",".join(str(v) for v in row) + "\n")

        logger.info(f"Exported CSV: {output_path}")
        return output_path

    def generate_html_report(
        self,
        batch_result: BatchExtractionResult,
        evaluation: Optional[EvaluationResult] = None,
        provider: str = "anthropic",
    ) -> Path:
        """Generate an interactive HTML report.

        Args:
            batch_result: Batch extraction results
            evaluation: Optional evaluation results
            provider: Provider name for labeling

        Returns:
            Path to generated HTML file
        """
        report_path = self.output_dir / f"report_{provider}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"

        # Generate Markdown first, then wrap in HTML
        md_content = self.generate_report(batch_result, evaluation, provider)
        md_path = self.output_dir / f"report_{provider}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"

        # Simple HTML wrapper with styling
        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LiverTox Extraction Report - {provider.upper()}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        .container {{
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{ color: #1a1a1a; border-bottom: 2px solid #0066cc; padding-bottom: 10px; }}
        h2 {{ color: #333; margin-top: 30px; }}
        h3 {{ color: #555; }}
        table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 10px; text-align: left; }}
        th {{ background: #f0f0f0; }}
        tr:nth-child(even) {{ background: #fafafa; }}
        .metric-good {{ color: #28a745; }}
        .metric-warn {{ color: #ffc107; }}
        .metric-bad {{ color: #dc3545; }}
        code {{ background: #f0f0f0; padding: 2px 6px; border-radius: 3px; }}
        pre {{ background: #f0f0f0; padding: 15px; border-radius: 5px; overflow-x: auto; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>LiverTox Extraction Report</h1>
        <p><strong>Provider:</strong> {provider.upper()}</p>
        <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

        <h2>Summary Statistics</h2>
        <table>
            <tr><th>Metric</th><th>Value</th></tr>
            <tr><td>Total Drugs Processed</td><td>{batch_result.total_drugs}</td></tr>
            <tr><td>Successful Extractions</td><td>{batch_result.successful_extractions}</td></tr>
            <tr><td>Failed Extractions</td><td>{batch_result.failed_extractions}</td></tr>
            <tr><td>Success Rate</td><td>{batch_result.get_success_rate():.1%}</td></tr>
            <tr><td>Average Completeness</td><td>{batch_result.get_average_completeness():.1%}</td></tr>
            <tr><td>Total Latency</td><td>{batch_result.total_latency_seconds:.1f}s</td></tr>
            <tr><td>Estimated Cost</td><td>${batch_result.get_total_cost_estimate():.4f}</td></tr>
        </table>

        <h2>All Extractions</h2>
        <table>
            <tr>
                <th>Drug Name</th>
                <th>DILI Score</th>
                <th>Injury Pattern</th>
                <th>Immune Mediated</th>
                <th>Risk Factors</th>
                <th>Confidence</th>
                <th>Latency</th>
            </tr>
            {"".join(self._generate_html_extraction_row(r) for r in batch_result.results)}
        </table>

        <footer style="margin-top: 40px; padding-top: 20px; border-top: 1px solid #ddd; color: #666;">
            <p>Generated by LiverTox Extraction Pipeline v0.1.0</p>
        </footer>
    </div>
</body>
</html>"""

        with open(report_path, "w") as f:
            f.write(html_content)

        logger.info(f"Generated HTML report: {report_path}")
        return report_path

    def _generate_html_extraction_row(self, result: ExtractionResult) -> str:
        """Generate HTML table row for an extraction result."""
        ext = result.extraction
        return f"""<tr>
            <td>{ext.drug_name}</td>
            <td>{ext.dili_likelihood_score.value if ext.dili_likelihood_score else '-'}</td>
            <td>{ext.injury_pattern.value if ext.injury_pattern else '-'}</td>
            <td>{ext.is_immune_mediated if ext.is_immune_mediated is not None else '-'}</td>
            <td>{len(ext.risk_factors) if ext.risk_factors else 0}</td>
            <td>{result.confidence.get_average_confidence():.2f}</td>
            <td>{result.latency_seconds:.2f}s</td>
        </tr>"""
