"""Pipeline runner for batch extraction.

Orchestrates the extraction process across multiple documents with
progress tracking, concurrency control, and checkpointing.
"""

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from ..extractors.anthropic_extractor import AnthropicExtractor
from ..extractors.base import BaseExtractor
from ..extractors.openai_extractor import OpenAIExtractor
from ..models.schemas import BatchExtractionResult, ExtractionResult
from ..parsers.xml_parser import LiverToxParser, ParsedDocument
from ..utils.config import Config
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for pipeline execution."""

    # Provider selection
    providers: list[str] = field(default_factory=lambda: ["anthropic"])

    # Concurrency
    max_workers: int = 3

    # Progress
    show_progress: bool = True

    # Checkpointing
    checkpoint_interval: int = 10  # Save checkpoint every N extractions
    resume_from_checkpoint: bool = True

    # Filtering
    drug_filter: Optional[list[str]] = None  # Only process these drugs if specified
    skip_cached: bool = True

    # Output
    save_individual_results: bool = True


class PipelineRunner:
    """Runs extraction pipeline on multiple documents."""

    def __init__(self, config: Config, pipeline_config: Optional[PipelineConfig] = None):
        """Initialize the pipeline runner.

        Args:
            config: Main configuration
            pipeline_config: Optional pipeline-specific configuration
        """
        self.config = config
        self.pipeline_config = pipeline_config or PipelineConfig()
        self.parser = LiverToxParser()
        self._extractors: dict[str, BaseExtractor] = {}
        self._progress_callback: Optional[Callable[[int, int, str], None]] = None

        # Initialize extractors for configured providers
        self._init_extractors()

    def _init_extractors(self) -> None:
        """Initialize extractors for configured providers."""
        for provider in self.pipeline_config.providers:
            if provider == "anthropic" and self.config.anthropic_api_key:
                self._extractors["anthropic"] = AnthropicExtractor(self.config)
            elif provider == "openai" and self.config.openai_api_key:
                self._extractors["openai"] = OpenAIExtractor(self.config)
            else:
                logger.warning(f"Cannot initialize extractor for {provider}: missing API key")

        if not self._extractors:
            raise ValueError("No extractors could be initialized. Check API keys.")

        logger.info(f"Initialized extractors: {list(self._extractors.keys())}")

    def set_progress_callback(self, callback: Callable[[int, int, str], None]) -> None:
        """Set callback for progress updates.

        Args:
            callback: Function(current, total, drug_name)
        """
        self._progress_callback = callback

    def run(
        self,
        input_dir: Optional[Path] = None,
        output_dir: Optional[Path] = None,
    ) -> dict[str, BatchExtractionResult]:
        """Run the extraction pipeline.

        Args:
            input_dir: Directory containing XML files (defaults to config)
            output_dir: Directory for output files (defaults to config)

        Returns:
            Dict mapping provider names to their batch results
        """
        input_dir = input_dir or self.config.input_dir
        output_dir = output_dir or self.config.output_dir

        # Ensure output directory exists
        output_dir.mkdir(parents=True, exist_ok=True)

        # Parse all documents
        logger.info(f"Parsing XML files from {input_dir}")
        documents = self.parser.parse_directory(input_dir)

        # Apply drug filter if specified
        if self.pipeline_config.drug_filter:
            filter_set = set(d.lower() for d in self.pipeline_config.drug_filter)
            documents = [d for d in documents if d.drug_name.lower() in filter_set]

        logger.info(f"Found {len(documents)} documents to process")

        # Run extraction for each provider
        results: dict[str, BatchExtractionResult] = {}

        for provider, extractor in self._extractors.items():
            logger.info(f"Running extraction with {provider}")
            batch_result = self._run_batch(
                documents=documents,
                extractor=extractor,
                provider=provider,
                output_dir=output_dir,
            )
            results[provider] = batch_result

            # Save batch results
            self._save_batch_results(batch_result, provider, output_dir)

        return results

    def _run_batch(
        self,
        documents: list[ParsedDocument],
        extractor: BaseExtractor,
        provider: str,
        output_dir: Path,
    ) -> BatchExtractionResult:
        """Run extraction on a batch of documents.

        Args:
            documents: List of parsed documents
            extractor: Extractor to use
            provider: Provider name
            output_dir: Output directory

        Returns:
            BatchExtractionResult with all extractions
        """
        batch_result = BatchExtractionResult(started_at=datetime.utcnow())

        # Load checkpoint if resuming
        checkpoint = self._load_checkpoint(provider, output_dir)
        processed_drugs = set(checkpoint.keys())

        # Add checkpointed results to batch
        for drug_name, result_data in checkpoint.items():
            result = ExtractionResult.model_validate(result_data)
            batch_result.add_result(result)

        # Filter out already processed documents
        remaining_docs = [d for d in documents if d.drug_name not in processed_drugs]

        if not remaining_docs:
            logger.info(f"All documents already processed for {provider}")
            batch_result.completed_at = datetime.utcnow()
            return batch_result

        logger.info(
            f"Processing {len(remaining_docs)} remaining documents "
            f"({len(processed_drugs)} already cached)"
        )

        # Process with thread pool
        checkpoint_counter = 0

        with ThreadPoolExecutor(max_workers=self.pipeline_config.max_workers) as executor:
            future_to_doc = {
                executor.submit(extractor.extract, doc): doc for doc in remaining_docs
            }

            for i, future in enumerate(as_completed(future_to_doc)):
                doc = future_to_doc[future]

                try:
                    result = future.result()
                    batch_result.add_result(result)

                    # Save individual result
                    if self.pipeline_config.save_individual_results:
                        self._save_individual_result(result, output_dir)

                    # Update checkpoint
                    checkpoint[doc.drug_name] = result.model_dump(mode="json")
                    checkpoint_counter += 1

                    if checkpoint_counter >= self.pipeline_config.checkpoint_interval:
                        self._save_checkpoint(checkpoint, provider, output_dir)
                        checkpoint_counter = 0

                    # Progress callback
                    if self._progress_callback:
                        self._progress_callback(
                            len(processed_drugs) + i + 1,
                            len(documents),
                            doc.drug_name,
                        )

                except Exception as e:
                    logger.error(f"Failed to extract {doc.drug_name}: {e}")
                    # Create error result
                    from ..models.schemas import DrugExtraction, ExtractionConfidence

                    error_result = ExtractionResult(
                        extraction=DrugExtraction(drug_name=doc.drug_name),
                        confidence=ExtractionConfidence(),
                        model_name=extractor.model_config.name,
                        model_provider=provider,
                        source_file=doc.file_path,
                        latency_seconds=0,
                        errors=[str(e)],
                    )
                    batch_result.add_result(error_result)

        # Final checkpoint save
        self._save_checkpoint(checkpoint, provider, output_dir)

        batch_result.completed_at = datetime.utcnow()
        return batch_result

    def _load_checkpoint(self, provider: str, output_dir: Path) -> dict:
        """Load checkpoint data for a provider."""
        if not self.pipeline_config.resume_from_checkpoint:
            return {}

        checkpoint_path = output_dir / f".checkpoint_{provider}.json"
        if checkpoint_path.exists():
            try:
                with open(checkpoint_path) as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load checkpoint: {e}")
        return {}

    def _save_checkpoint(self, checkpoint: dict, provider: str, output_dir: Path) -> None:
        """Save checkpoint data for a provider."""
        checkpoint_path = output_dir / f".checkpoint_{provider}.json"
        try:
            with open(checkpoint_path, "w") as f:
                json.dump(checkpoint, f, indent=2, default=str)
        except Exception as e:
            logger.warning(f"Failed to save checkpoint: {e}")

    def _save_individual_result(self, result: ExtractionResult, output_dir: Path) -> None:
        """Save individual extraction result to file."""
        result_dir = output_dir / "extractions"
        result_dir.mkdir(exist_ok=True)

        result_path = result_dir / f"{result.extraction.drug_name}.json"
        try:
            with open(result_path, "w") as f:
                json.dump(result.model_dump(mode="json"), f, indent=2, default=str)
        except Exception as e:
            logger.warning(f"Failed to save result for {result.extraction.drug_name}: {e}")

    def _save_batch_results(
        self, batch_result: BatchExtractionResult, provider: str, output_dir: Path
    ) -> None:
        """Save complete batch results to file."""
        batch_path = output_dir / f"batch_results_{provider}.json"
        try:
            with open(batch_path, "w") as f:
                json.dump(batch_result.model_dump(mode="json"), f, indent=2, default=str)
            logger.info(f"Saved batch results to {batch_path}")
        except Exception as e:
            logger.error(f"Failed to save batch results: {e}")


class ProgressBar:
    """Simple console progress bar."""

    def __init__(self, total: int, desc: str = "Processing"):
        self.total = total
        self.desc = desc
        self.current = 0
        self.start_time = time.time()

    def update(self, current: int, total: int, item: str) -> None:
        """Update progress display."""
        self.current = current
        elapsed = time.time() - self.start_time
        rate = current / elapsed if elapsed > 0 else 0
        eta = (total - current) / rate if rate > 0 else 0

        bar_width = 30
        filled = int(bar_width * current / total)
        bar = "=" * filled + "-" * (bar_width - filled)

        print(
            f"\r{self.desc}: [{bar}] {current}/{total} "
            f"({rate:.1f}/s, ETA: {eta:.0f}s) - {item}",
            end="",
            flush=True,
        )

        if current == total:
            print()  # New line when complete


def run_pipeline(
    input_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    providers: Optional[list[str]] = None,
    max_workers: int = 3,
    show_progress: bool = True,
) -> dict[str, BatchExtractionResult]:
    """Convenience function to run the extraction pipeline.

    Args:
        input_dir: Input directory with XML files
        output_dir: Output directory for results
        providers: List of providers to use (default: ["anthropic"])
        max_workers: Maximum concurrent workers
        show_progress: Show progress bar

    Returns:
        Dict mapping provider names to batch results
    """
    from ..utils.config import get_config

    config = get_config()
    config.ensure_directories()

    # Validate config
    issues = config.validate()
    if issues:
        for issue in issues:
            logger.error(issue)
        raise ValueError("Configuration validation failed")

    pipeline_config = PipelineConfig(
        providers=providers or ["anthropic"],
        max_workers=max_workers,
        show_progress=show_progress,
    )

    runner = PipelineRunner(config, pipeline_config)

    if show_progress:
        progress = ProgressBar(0, "Extracting")
        runner.set_progress_callback(progress.update)

    return runner.run(
        input_dir=Path(input_dir) if input_dir else None,
        output_dir=Path(output_dir) if output_dir else None,
    )
