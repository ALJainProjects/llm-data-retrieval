#!/usr/bin/env python3
"""LiverTox Data Extraction Pipeline - Main Entry Point.

A production-quality pipeline to extract structured hepatotoxicity data
from LiverTox XML files using Large Language Models.

Usage:
    python main.py --help
    python main.py extract --input livertox/ --output outputs/
    python main.py evaluate --results outputs/batch_results_anthropic.json
    python main.py report --results outputs/batch_results_anthropic.json
"""

import argparse
import json
import sys
from pathlib import Path


def setup_environment():
    """Set up the Python path and environment."""
    # Add src to path
    src_path = Path(__file__).parent / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path.parent))


def cmd_extract(args):
    """Run the extraction pipeline."""
    from src.pipeline.runner import PipelineConfig, PipelineRunner, ProgressBar
    from src.utils.config import Config
    from src.utils.logging_config import setup_logging

    # Set up logging
    setup_logging(level=args.log_level)

    # Load configuration
    config = Config.from_env(args.keys_file)
    config.ensure_directories()

    # Override with command line args
    if args.input:
        config.input_dir = Path(args.input)
    if args.output:
        config.output_dir = Path(args.output)

    # Validate
    issues = config.validate()
    if issues:
        for issue in issues:
            print(f"ERROR: {issue}")
        sys.exit(1)

    # Set up pipeline
    providers = args.providers.split(",") if args.providers else ["anthropic"]
    pipeline_config = PipelineConfig(
        providers=providers,
        max_workers=args.workers,
        show_progress=not args.quiet,
        drug_filter=args.drugs.split(",") if args.drugs else None,
    )

    runner = PipelineRunner(config, pipeline_config)

    # Set up progress bar
    if not args.quiet:
        progress = ProgressBar(0, "Extracting")
        runner.set_progress_callback(progress.update)

    # Run extraction
    print(f"\nStarting extraction from {config.input_dir}")
    print(f"Using providers: {', '.join(providers)}")
    print(f"Output directory: {config.output_dir}\n")

    results = runner.run()

    # Print summary
    for provider, batch_result in results.items():
        print(f"\n{provider.upper()} Results:")
        print(f"  Total drugs: {batch_result.total_drugs}")
        print(f"  Successful: {batch_result.successful_extractions}")
        print(f"  Failed: {batch_result.failed_extractions}")
        print(f"  Success rate: {batch_result.get_success_rate():.1%}")
        print(f"  Average completeness: {batch_result.get_average_completeness():.1%}")
        print(f"  Total latency: {batch_result.total_latency_seconds:.1f}s")
        print(f"  Estimated cost: ${batch_result.get_total_cost_estimate():.4f}")

    print(f"\nResults saved to {config.output_dir}")


def cmd_evaluate(args):
    """Run evaluation against ground truth."""
    from src.evaluation.evaluator import Evaluator
    from src.models.schemas import BatchExtractionResult
    from src.utils.logging_config import setup_logging

    setup_logging(level=args.log_level)

    # Load results
    results_path = Path(args.results)
    if not results_path.exists():
        print(f"ERROR: Results file not found: {results_path}")
        sys.exit(1)

    with open(results_path) as f:
        data = json.load(f)

    batch_result = BatchExtractionResult.model_validate(data)

    # Run evaluation
    gt_path = Path(args.ground_truth) if args.ground_truth else None
    evaluator = Evaluator(gt_path)

    print(f"\nEvaluating {len(batch_result.results)} extractions against ground truth...")

    eval_result = evaluator.evaluate(batch_result)

    # Print results
    print("\nEvaluation Results:")
    print(f"  Predictions evaluated: {eval_result.num_predictions}")
    print(f"  Ground truth items: {eval_result.num_ground_truth}")
    print(f"  Overall accuracy: {eval_result.overall_metrics.overall_accuracy:.1%}")
    print(f"  Average F1: {eval_result.overall_metrics.average_f1:.3f}")

    print("\nPer-Field Accuracy:")
    for field, metrics in eval_result.overall_metrics.field_metrics.items():
        if metrics.total_comparisons > 0:
            print(f"  {field}: {metrics.accuracy:.1%} (F1: {metrics.f1:.3f})")

    if eval_result.error_samples:
        print("\nSample Errors:")
        for error in eval_result.error_samples[:5]:
            print(f"  {error['drug_name']}: {error['field']} = {error['predicted']} (expected {error['ground_truth']})")


def cmd_report(args):
    """Generate reports from extraction results."""
    from src.evaluation.evaluator import Evaluator
    from src.models.schemas import BatchExtractionResult
    from src.reporting.report_generator import ReportGenerator
    from src.utils.logging_config import setup_logging

    setup_logging(level=args.log_level)

    # Load results
    results_path = Path(args.results)
    if not results_path.exists():
        print(f"ERROR: Results file not found: {results_path}")
        sys.exit(1)

    with open(results_path) as f:
        data = json.load(f)

    batch_result = BatchExtractionResult.model_validate(data)

    # Run evaluation if ground truth available
    eval_result = None
    gt_path = Path(args.ground_truth) if args.ground_truth else Path("ground_truth/annotations.json")
    if gt_path.exists():
        evaluator = Evaluator(gt_path)
        eval_result = evaluator.evaluate(batch_result)

    # Determine provider from filename
    provider = "anthropic"
    if "openai" in results_path.stem:
        provider = "openai"

    # Generate reports
    output_dir = Path(args.output) if args.output else results_path.parent
    generator = ReportGenerator(output_dir)

    print(f"\nGenerating reports for {len(batch_result.results)} extractions...")

    # Markdown report
    md_path = generator.generate_report(batch_result, eval_result, provider)
    print(f"  Markdown report: {md_path}")

    # HTML report
    if args.html:
        html_path = generator.generate_html_report(batch_result, eval_result, provider)
        print(f"  HTML report: {html_path}")

    # CSV export
    if args.csv:
        csv_path = generator.export_csv(batch_result)
        print(f"  CSV export: {csv_path}")

    # JSON export
    if args.json:
        json_path = generator.export_json(batch_result)
        print(f"  JSON export: {json_path}")

    print("\nDone!")


def cmd_parse(args):
    """Parse XML files and show statistics."""
    from src.parsers.xml_parser import LiverToxParser

    parser = LiverToxParser()

    input_dir = Path(args.input)
    if not input_dir.exists():
        print(f"ERROR: Input directory not found: {input_dir}")
        sys.exit(1)

    print(f"\nParsing XML files from {input_dir}...")

    documents = parser.parse_directory(input_dir)

    print(f"\nParsed {len(documents)} documents")

    if args.verbose:
        for doc in documents:
            print(f"\n{doc.drug_name}:")
            print(f"  Hepatotoxicity section: {'Yes' if doc.hepatotoxicity else 'No'}")
            print(f"  Overview section: {'Yes' if doc.overview else 'No'}")
            print(f"  Full text length: {len(doc.full_text):,} chars")

    # Statistics
    with_hepatotox = sum(1 for d in documents if d.hepatotoxicity)
    with_overview = sum(1 for d in documents if d.overview)
    avg_length = sum(len(d.full_text) for d in documents) / len(documents) if documents else 0

    print(f"\nStatistics:")
    print(f"  With hepatotoxicity section: {with_hepatotox}/{len(documents)}")
    print(f"  With overview section: {with_overview}/{len(documents)}")
    print(f"  Average document length: {avg_length:,.0f} chars")


def main():
    """Main entry point."""
    setup_environment()

    parser = argparse.ArgumentParser(
        description="LiverTox Data Extraction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py extract --input livertox/ --output outputs/
  python main.py extract --providers anthropic,openai --workers 5
  python main.py evaluate --results outputs/batch_results_anthropic.json
  python main.py report --results outputs/batch_results_anthropic.json --html --csv
  python main.py parse --input livertox/ --verbose
        """,
    )

    # Global options
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Extract command
    extract_parser = subparsers.add_parser("extract", help="Run extraction pipeline")
    extract_parser.add_argument("--input", "-i", help="Input directory with XML files")
    extract_parser.add_argument("--output", "-o", help="Output directory for results")
    extract_parser.add_argument(
        "--providers",
        "-p",
        default="anthropic",
        help="Comma-separated list of providers (anthropic,openai)",
    )
    extract_parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=3,
        help="Max concurrent workers (default: 3)",
    )
    extract_parser.add_argument(
        "--keys-file",
        "-k",
        help="Path to API keys file (default: keys.txt)",
    )
    extract_parser.add_argument(
        "--drugs",
        "-d",
        help="Comma-separated list of drug names to process (default: all)",
    )
    extract_parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress progress output",
    )

    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate extraction results")
    eval_parser.add_argument("--results", "-r", required=True, help="Path to batch results JSON")
    eval_parser.add_argument(
        "--ground-truth",
        "-g",
        help="Path to ground truth annotations (default: ground_truth/annotations.json)",
    )

    # Report command
    report_parser = subparsers.add_parser("report", help="Generate reports")
    report_parser.add_argument("--results", "-r", required=True, help="Path to batch results JSON")
    report_parser.add_argument("--output", "-o", help="Output directory for reports")
    report_parser.add_argument(
        "--ground-truth",
        "-g",
        help="Path to ground truth annotations",
    )
    report_parser.add_argument("--html", action="store_true", help="Generate HTML report")
    report_parser.add_argument("--csv", action="store_true", help="Export to CSV")
    report_parser.add_argument("--json", action="store_true", help="Export to JSON")

    # Parse command
    parse_parser = subparsers.add_parser("parse", help="Parse XML files and show statistics")
    parse_parser.add_argument("--input", "-i", default="livertox", help="Input directory")
    parse_parser.add_argument("--verbose", "-v", action="store_true", help="Show details per file")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    # Dispatch to command handler
    commands = {
        "extract": cmd_extract,
        "evaluate": cmd_evaluate,
        "report": cmd_report,
        "parse": cmd_parse,
    }

    try:
        commands[args.command](args)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\nERROR: {e}")
        if args.log_level == "DEBUG":
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
