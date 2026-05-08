"""Configuration helpers for the paper summarizer system."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .exceptions import ConfigurationError

ProviderName = Literal["OpenRouter", "DeepSeek", "Gemini"]
SummaryDepth = Literal["Quick", "Detailed", "PhD-level"]
SourceDetailLevel = Literal["Standard", "Detailed", "Comprehensive"]
APP_SCHEMA_VERSION = "v23-token-efficient"


@dataclass(frozen=True)
class AgentTokenBudgets:
    """Per-agent maximum output token limits.

    Smaller agents like Metadata need far fewer output tokens than the
    Targeted Extraction or Synthesis agents.  Setting appropriate caps
    prevents token waste and reduces latency.
    """

    metadata: int = 2048
    methodology: int = 4096
    findings: int = 6144
    critical_review: int = 4096
    targeted_extraction: int = 16384
    verifier: int = 4096
    synthesis: int = 16384


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime configuration selected from the Streamlit sidebar.

    No default model is supplied intentionally. The user must provide the exact
    model ID they want to run, so the app never silently switches to a hidden
    fallback model.
    """

    provider: ProviderName
    api_key: str
    model: str
    summary_depth: SummaryDepth
    use_json_mode: bool = True
    max_chunks_per_agent: int = 40
    chunk_size: int = 2200
    chunk_overlap: int = 400
    temperature: float = 0.1
    max_output_tokens: int = 24000
    custom_questions: str = ""
    source_detail_level: SourceDetailLevel = "Detailed"
    persist_to_database: bool = False
    use_database_cache: bool = True
    embedding_provider: str = ""          # "", "same", "Gemini", or "OpenRouter"
    embedding_model: str = ""
    embedding_api_key: str = ""           # Only needed when embedding_provider is separate from chat provider
    agent_token_budgets: AgentTokenBudgets = field(default_factory=AgentTokenBudgets)

    def validate(self) -> None:
        """Validate user configuration before any expensive work starts."""
        if self.provider not in {"OpenRouter", "DeepSeek", "Gemini"}:
            raise ConfigurationError("Unsupported provider. Choose OpenRouter, DeepSeek, or Gemini.")

        if not self.api_key or not self.api_key.strip():
            raise ConfigurationError("API key is required. Enter it in the sidebar or Streamlit secrets.")

        if not self.model or not self.model.strip():
            raise ConfigurationError("Model name is required. Please enter the exact model ID you want to use.")

        if not 3 <= self.max_chunks_per_agent <= 80:
            raise ConfigurationError("max_chunks_per_agent must be between 3 and 80.")

        if not 500 <= self.chunk_size <= 8000:
            raise ConfigurationError("chunk_size must be between 500 and 8,000 characters.")

        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ConfigurationError("chunk_overlap must be non-negative and smaller than chunk_size.")

        if not 0 <= self.temperature <= 1:
            raise ConfigurationError("temperature must be between 0 and 1.")

        if not 512 <= self.max_output_tokens <= 64000:
            raise ConfigurationError("max_output_tokens must be between 512 and 64,000.")

        if self.custom_questions and len(self.custom_questions) > 8000:
            raise ConfigurationError("custom_questions is too long. Keep it under 8,000 characters.")

        if self.source_detail_level not in {"Standard", "Detailed", "Comprehensive"}:
            raise ConfigurationError("source_detail_level must be Standard, Detailed, or Comprehensive.")

        if not isinstance(self.persist_to_database, bool):
            raise ConfigurationError("persist_to_database must be a boolean value.")

        if not isinstance(self.use_database_cache, bool):
            raise ConfigurationError("use_database_cache must be a boolean value.")

        if self.embedding_provider not in {"", "same", "Gemini", "OpenRouter"}:
            raise ConfigurationError("embedding_provider must be Disabled, same, Gemini, or OpenRouter.")

        if self.embedding_provider in {"Gemini", "OpenRouter"}:
            if not self.embedding_api_key or not self.embedding_api_key.strip():
                raise ConfigurationError(f"{self.embedding_provider} embedding API key is required.")
            if not self.embedding_model or not self.embedding_model.strip():
                raise ConfigurationError(f"{self.embedding_provider} embedding model ID is required.")

        if self.embedding_provider == "same" and not self.embedding_model.strip():
            raise ConfigurationError("Embedding model ID is required when using the same provider for embeddings.")


def provider_base_url(provider: ProviderName) -> str:
    """Return the OpenAI-compatible base URL for the selected provider."""
    if provider == "OpenRouter":
        return "https://openrouter.ai/api/v1"
    if provider == "DeepSeek":
        return "https://api.deepseek.com"
    if provider == "Gemini":
        return "https://generativelanguage.googleapis.com/v1beta/openai/"
    raise ConfigurationError(f"Unsupported provider: {provider}")
