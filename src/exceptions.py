"""Custom exception types used across the application.

Keeping dedicated exception classes makes UI error handling cleaner and avoids
showing confusing low-level stack traces to normal users.
"""


class AppError(Exception):
    """Base class for expected application errors."""


class ConfigurationError(AppError):
    """Raised when provider, API key, or model configuration is invalid."""


class PDFExtractionError(AppError):
    """Raised when the uploaded PDF cannot be parsed reliably."""


class ChunkingError(AppError):
    """Raised when paper text cannot be chunked."""


class LLMProviderError(AppError):
    """Raised when the selected LLM provider/model returns an error."""


class AgentValidationError(AppError):
    """Raised when an agent response is not valid JSON or schema-compliant."""


class PipelineError(AppError):
    """Raised when the end-to-end analysis pipeline fails."""


class DatabaseConfigurationError(AppError):
    """Raised when database URL or migration configuration is missing/invalid."""


class DatabaseConnectionError(AppError):
    """Raised when PostgreSQL cannot be reached."""


class DatabasePersistenceError(AppError):
    """Raised when saving analysis results to PostgreSQL fails."""
