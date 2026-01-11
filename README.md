# LiverTox Data Extraction Pipeline

A production-quality pipeline for extracting structured hepatotoxicity data from LiverTox XML documents using Large Language Models.

## Overview

This project extracts 15 structured fields from clinical drug documents describing drug-induced liver injury (DILI). It uses LLMs (Anthropic Claude / OpenAI GPT) to parse narrative medical text and output validated, structured data.

### Key Results

| Metric | Value |
|--------|-------|
| Drugs Processed | 84 |
| Extraction Success Rate | **100%** |
| DILI Likelihood Accuracy | **100%** |
| Overall Field Accuracy | 68.1% |
| Average Cost per Drug | ~$0.032 |
| Processing Speed | ~6.2s per drug |

## Features

- **Multi-Provider Support**: Works with both Anthropic Claude and OpenAI GPT models
- **Robust Extraction**: Comprehensive Pydantic schemas for all 15 DILI-related fields
- **Smart Caching**: Avoids redundant API calls; resume interrupted runs
- **Evaluation Framework**: Precision, recall, F1, and calibration metrics
- **Multiple Output Formats**: JSON, CSV, Markdown, and interactive HTML reports
- **Production Ready**: Retry logic, structured logging, progress tracking, cost estimation
- **Well Tested**: 50 unit tests with 100% pass rate

## Quick Start

### Installation

```bash
# Clone the repository
cd llm-retrieval-interview-main

# Install dependencies
pip install -e ".[dev]"

# Set up API keys (edit keys.txt or set environment variables)
export ANTHROPIC_API_KEY="your-key-here"
# or
export OPENAI_API_KEY="your-key-here"
```

### Basic Usage

```bash
# Extract data from all drugs
python main.py extract

# Extract specific drugs only
python main.py extract --drugs "Acetaminophen,Warfarin,Metformin"

# Use multiple workers for faster processing
python main.py extract --workers 5

# Use OpenAI instead of Anthropic
python main.py extract --providers openai
```

### Evaluation & Reporting

```bash
# Evaluate extraction accuracy against ground truth
python main.py evaluate --results outputs/batch_results_anthropic.json

# Generate comprehensive reports
python main.py report --results outputs/batch_results_anthropic.json --html --csv

# Parse XML files and show statistics
python main.py parse --input livertox/ --verbose
```

## Project Structure

```
llm-retrieval-interview-main/
├── main.py                          # CLI entry point
├── pyproject.toml                   # Project configuration
├── keys.txt                         # API keys (gitignored in production)
├── PROJECT_REQUIREMENTS.md          # Original interview requirements
│
├── src/
│   ├── models/
│   │   └── schemas.py               # Pydantic data models (15 fields)
│   │
│   ├── parsers/
│   │   └── xml_parser.py            # LiverTox XML parsing
│   │
│   ├── extractors/
│   │   ├── base.py                  # Base extractor with caching & prompts
│   │   ├── anthropic_extractor.py   # Claude integration
│   │   └── openai_extractor.py      # GPT integration
│   │
│   ├── evaluation/
│   │   ├── metrics.py               # Accuracy, F1, calibration metrics
│   │   ├── ground_truth.py          # Ground truth management
│   │   └── evaluator.py             # Evaluation orchestration
│   │
│   ├── pipeline/
│   │   └── runner.py                # Batch processing with progress
│   │
│   ├── reporting/
│   │   └── report_generator.py      # MD/HTML/CSV report generation
│   │
│   └── utils/
│       ├── config.py                # Configuration management
│       └── logging_config.py        # Structured logging setup
│
├── tests/
│   ├── test_schemas.py              # Schema validation tests
│   ├── test_xml_parser.py           # XML parser tests
│   └── test_evaluation.py           # Evaluation metric tests
│
├── ground_truth/
│   └── annotations.json             # Hand-annotated gold standard (15 drugs)
│
├── livertox/                        # Source XML files (85 drugs)
│   ├── Acetaminophen.xml
│   ├── Warfarin.xml
│   └── ...
│
└── outputs/                         # Generated results
    ├── batch_results_anthropic.json # All extractions
    ├── extractions/                 # Individual drug JSONs
    ├── report_*.md                  # Markdown reports
    ├── report_*.html                # HTML reports
    └── results.csv                  # CSV export
```

## Extracted Fields

The pipeline extracts 15 structured fields from each drug document:

| Field | Type | Description |
|-------|------|-------------|
| `drug_name` | string | Name of the drug (required) |
| `dili_likelihood_score` | enum | DILI category: A, B, C, D, E, E*, X |
| `injury_pattern` | enum | hepatocellular, cholestatic, mixed, etc. |
| `fraction_patients_with_enzyme_elevation` | float | Proportion with elevated enzymes (0-1) |
| `fraction_patients_with_dili` | float | Proportion developing DILI (0-1) |
| `risk_factors` | list | Risk factors with supporting quotes |
| `safe_dose` | object | Safe dosage {value, unit, frequency} |
| `toxic_dose` | object | Toxic dosage {value, unit, frequency} |
| `onset_time` | object | Time to injury {min, max, typical, unit} |
| `peak_alt` | float | Peak ALT in ULN multiples |
| `peak_alp` | float | Peak ALP in ULN multiples |
| `r_ratio` | float | ALT/ALP ratio for classification |
| `bilirubin_peak` | float | Peak bilirubin in ULN multiples |
| `is_immune_mediated` | boolean | Whether injury is immune-mediated |
| `regulatory_status` | enum | approved, withdrawn, investigational |

## DILI Likelihood Categories

| Category | Description |
|----------|-------------|
| **A** | Well-known cause of clinically apparent liver injury (>50 cases) |
| **B** | Highly likely cause (multiple convincing reports) |
| **C** | Probable cause (some reports, possible confounders) |
| **D** | Possible cause (few reports, significant confounders) |
| **E** | Unlikely cause (possible but unproven) |
| **E*** | Suspected but unproven cause |
| **X** | Insufficient data or contradictory evidence |

## Configuration

### Environment Variables

```bash
ANTHROPIC_API_KEY      # Anthropic API key
OPENAI_API_KEY         # OpenAI API key
DEFAULT_PROVIDER       # Default: "anthropic"
MAX_CONCURRENT_REQUESTS # Default: 5
LOG_LEVEL              # Default: "INFO"
```

### API Keys File

Create a `keys.txt` file:
```
ANTHROPIC_API_KEY="sk-ant-..."
OPENAI_API_KEY="sk-..."
```

## Development

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_schemas.py -v
```

### Code Quality

```bash
# Format code
black src/ tests/ main.py

# Lint
ruff check src/ tests/ main.py

# Type checking (optional)
mypy src/
```

## Output Examples

### Sample Extraction (Acetaminophen)

```json
{
  "drug_name": "Acetaminophen",
  "dili_likelihood_score": "A",
  "injury_pattern": "hepatocellular",
  "fraction_patients_with_enzyme_elevation": 0.39,
  "is_immune_mediated": false,
  "regulatory_status": "approved",
  "risk_factors": [
    {"factor": "fasting", "supporting_quote": "..."},
    {"factor": "chronic alcohol use", "supporting_quote": "..."},
    {"factor": "malnutrition", "supporting_quote": "..."}
  ],
  "onset_time": {
    "min_value": 1,
    "max_value": 3,
    "typical_value": 2,
    "unit": "days"
  },
  "toxic_dose": {
    "value": 7.5,
    "unit": "g",
    "frequency": "single dose"
  }
}
```

### Evaluation Output

```
Evaluation Results:
  Predictions evaluated: 84
  Ground truth items: 15
  Overall accuracy: 68.1%
  Average F1: 1.425

Per-Field Accuracy:
  dili_likelihood_score: 100.0% (F1: 1.000)
  injury_pattern: 46.7% (F1: 0.538)
  is_immune_mediated: 60.0% (F1: 0.667)
  regulatory_status: 93.3% (F1: 0.933)
```

## Cost Analysis

Based on Claude Sonnet pricing:

| Scale | Estimated Cost |
|-------|---------------|
| 84 drugs (this dataset) | $2.71 |
| 100 drugs | ~$3.20 |
| 1,000 drugs | ~$32.00 |
| 10,000 drugs | ~$320.00 |

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  XML Files  │────▶│  XML Parser │────▶│  Parsed Doc │
└─────────────┘     └─────────────┘     └──────┬──────┘
                                               │
                                               ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Results   │◀────│  Extractor  │◀────│   Prompt    │
└──────┬──────┘     └─────────────┘     └─────────────┘
       │                   │
       │                   ▼
       │            ┌─────────────┐
       │            │    Cache    │
       │            └─────────────┘
       ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Evaluator  │────▶│   Metrics   │────▶│   Reports   │
└─────────────┘     └─────────────┘     └─────────────┘
```

## Limitations & Future Work

### Current Limitations
- Some fields (peak_alt, peak_alp, bilirubin_peak) have lower extraction rates due to sparse data
- Ground truth is limited to 15 drugs
- One malformed XML file (HepC.xml) is skipped

### Potential Improvements
- Add OpenAI structured outputs for better JSON reliability
- Implement ensemble extraction (run both providers, merge results)
- Expand ground truth annotations
- Add confidence calibration visualization
- Implement active learning for ground truth expansion

## License

This project was created as part of a technical interview. See `PROJECT_REQUIREMENTS.md` for the original requirements.

## Acknowledgments

- Data source: [LiverTox Database](https://www.ncbi.nlm.nih.gov/books/NBK547852/) from NIDDK
- Built with: [Anthropic Claude](https://www.anthropic.com/), [Pydantic](https://docs.pydantic.dev/), [lxml](https://lxml.de/)
