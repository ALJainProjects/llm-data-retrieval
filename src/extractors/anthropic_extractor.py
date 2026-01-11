"""Anthropic Claude-based extractor for LiverTox data.

Uses Claude models for high-quality hepatotoxicity data extraction.
"""

from typing import Optional

import anthropic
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


class AnthropicExtractor(BaseExtractor):
    """Extractor using Anthropic's Claude models."""

    def __init__(self, config: Config, model_config: Optional[ModelConfig] = None):
        """Initialize the Anthropic extractor.

        Args:
            config: Main configuration
            model_config: Optional model-specific configuration
        """
        super().__init__(config, model_config)

        if not config.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for AnthropicExtractor")

        self._client = anthropic.Anthropic(api_key=config.anthropic_api_key)
        logger.info(f"Initialized AnthropicExtractor with model {self.model_config.name}")

    @property
    def provider(self) -> str:
        return "anthropic"

    @retry(
        retry=retry_if_exception_type(
            (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.APITimeoutError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        before_sleep=lambda retry_state: logger.warning(
            f"Retrying Anthropic API call (attempt {retry_state.attempt_number})"
        ),
    )
    def _call_api(self, messages: list[dict[str, str]]) -> tuple[str, int, int]:
        """Make API call to Anthropic.

        Args:
            messages: List of message dicts with 'role' and 'content'

        Returns:
            Tuple of (response_text, input_tokens, output_tokens)
        """
        # Separate system message from user/assistant messages
        system_content = ""
        api_messages = []

        for msg in messages:
            if msg["role"] == "system":
                system_content = msg["content"]
            else:
                api_messages.append(msg)

        # Make API call
        response = self._client.messages.create(
            model=self.model_config.name,
            max_tokens=self.model_config.max_tokens,
            temperature=self.model_config.temperature,
            system=system_content,
            messages=api_messages,
        )

        # Extract response text
        response_text = ""
        for block in response.content:
            if hasattr(block, "text"):
                response_text += block.text

        # Get token usage
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

        return response_text, input_tokens, output_tokens
