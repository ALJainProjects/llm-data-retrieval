"""Configuration management for the LiverTox extraction pipeline.

Handles loading API keys, setting defaults, and managing runtime configuration.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


@dataclass
class ModelConfig:
    """Configuration for an LLM model."""
    name: str
    provider: str
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout_seconds: int = 120


@dataclass
class Config:
    """Main configuration for the extraction pipeline."""

    # API Keys
    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None

    # Model configurations
    anthropic_model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            name="claude-sonnet-4-20250514",
            provider="anthropic",
            temperature=0.0,
            max_tokens=4096,
        )
    )
    openai_model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            name="gpt-4o",
            provider="openai",
            temperature=0.0,
            max_tokens=4096,
        )
    )

    # Pipeline settings
    default_provider: str = "anthropic"
    max_concurrent_requests: int = 5
    retry_attempts: int = 3
    retry_delay_seconds: float = 1.0

    # Paths
    input_dir: Path = field(default_factory=lambda: Path("livertox"))
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    cache_dir: Path = field(default_factory=lambda: Path("outputs/.cache"))
    ground_truth_path: Path = field(default_factory=lambda: Path("ground_truth/annotations.json"))

    # Extraction settings
    max_context_chars: int = 50000
    enable_caching: bool = True

    # Logging
    log_level: str = "INFO"
    log_file: Optional[Path] = None

    @classmethod
    def from_env(cls, env_file: Optional[str | Path] = None) -> "Config":
        """Load configuration from environment variables.

        Args:
            env_file: Optional path to .env file or keys.txt

        Returns:
            Config instance with loaded values
        """
        config = cls()

        # Try to load from specified file
        if env_file:
            config._load_keys_file(Path(env_file))
        else:
            # Try common locations
            for path in ["keys.txt", ".env", "../keys.txt"]:
                if Path(path).exists():
                    config._load_keys_file(Path(path))
                    break

        # Also load from environment
        load_dotenv()

        # Override with environment variables
        if os.environ.get("ANTHROPIC_API_KEY"):
            config.anthropic_api_key = os.environ["ANTHROPIC_API_KEY"]
        if os.environ.get("OPENAI_API_KEY"):
            config.openai_api_key = os.environ["OPENAI_API_KEY"]

        # Load other settings from env
        if os.environ.get("DEFAULT_PROVIDER"):
            config.default_provider = os.environ["DEFAULT_PROVIDER"]
        if os.environ.get("MAX_CONCURRENT_REQUESTS"):
            config.max_concurrent_requests = int(os.environ["MAX_CONCURRENT_REQUESTS"])
        if os.environ.get("LOG_LEVEL"):
            config.log_level = os.environ["LOG_LEVEL"]

        return config

    def _load_keys_file(self, path: Path) -> None:
        """Load API keys from a keys.txt or .env style file."""
        if not path.exists():
            return

        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                if "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")

                    if key == "ANTHROPIC_API_KEY":
                        self.anthropic_api_key = value
                    elif key == "OPENAI_API_KEY":
                        self.openai_api_key = value

    def validate(self) -> list[str]:
        """Validate configuration and return list of issues."""
        issues = []

        if not self.anthropic_api_key and not self.openai_api_key:
            issues.append("No API keys configured. Set ANTHROPIC_API_KEY or OPENAI_API_KEY.")

        if self.default_provider == "anthropic" and not self.anthropic_api_key:
            issues.append("Default provider is 'anthropic' but ANTHROPIC_API_KEY is not set.")

        if self.default_provider == "openai" and not self.openai_api_key:
            issues.append("Default provider is 'openai' but OPENAI_API_KEY is not set.")

        if not self.input_dir.exists():
            issues.append(f"Input directory does not exist: {self.input_dir}")

        return issues

    def ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ground_truth_path.parent.mkdir(parents=True, exist_ok=True)

    def get_model_config(self, provider: Optional[str] = None) -> ModelConfig:
        """Get model configuration for specified or default provider."""
        provider = provider or self.default_provider
        if provider == "anthropic":
            return self.anthropic_model
        elif provider == "openai":
            return self.openai_model
        else:
            raise ValueError(f"Unknown provider: {provider}")


# Global config instance (lazy-loaded)
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config.from_env()
    return _config


def set_config(config: Config) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config
