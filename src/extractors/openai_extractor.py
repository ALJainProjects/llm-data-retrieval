"""OpenAI GPT-based extractor for LiverTox data.

Uses OpenAI models for hepatotoxicity data extraction.
"""

from typing import Optional

import openai
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..utils.config import Config, ModelConfig
from ..utils.logging_config import get_logger
from .base import BaseExtractor

logger = get_logger(__name__)


class OpenAIExtractor(BaseExtractor):
    """Extractor using OpenAI's GPT models."""

    def __init__(self, config: Config, model_config: Optional[ModelConfig] = None):
        """Initialize the OpenAI extractor.

        Args:
            config: Main configuration
            model_config: Optional model-specific configuration
        """
        super().__init__(config, model_config)

        if not config.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAIExtractor")

        self._client = openai.OpenAI(api_key=config.openai_api_key)
        logger.info(f"Initialized OpenAIExtractor with model {self.model_config.name}")

    @property
    def provider(self) -> str:
        return "openai"

    @retry(
        retry=retry_if_exception_type(
            (openai.APIConnectionError, openai.RateLimitError, openai.APITimeoutError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        before_sleep=lambda retry_state: logger.warning(
            f"Retrying OpenAI API call (attempt {retry_state.attempt_number})"
        ),
    )
    def _call_api(self, messages: list[dict[str, str]]) -> tuple[str, int, int]:
        """Make API call to OpenAI.

        Args:
            messages: List of message dicts with 'role' and 'content'

        Returns:
            Tuple of (response_text, input_tokens, output_tokens)
        """
        # Make API call with JSON mode
        response = self._client.chat.completions.create(
            model=self.model_config.name,
            max_tokens=self.model_config.max_tokens,
            temperature=self.model_config.temperature,
            messages=messages,
            response_format={"type": "json_object"},
        )

        # Extract response text
        response_text = response.choices[0].message.content or ""

        # Get token usage
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0

        return response_text, input_tokens, output_tokens
