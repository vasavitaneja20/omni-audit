"""Application settings and deferred service credential validation."""

from dataclasses import dataclass, field
import math
import os

from dotenv import load_dotenv


class ConfigurationError(ValueError):
	"""Raised when a service is initialized without its required settings."""


def _environment_int(name: str, default: int) -> int:
	value = os.getenv(name)
	if value is None:
		return default
	try:
		return int(value)
	except ValueError as error:
		raise ConfigurationError(f"{name} must be an integer") from error


def _environment_float(name: str, default: float) -> float:
	value = os.getenv(name)
	if value is None:
		return default
	try:
		return float(value)
	except ValueError as error:
		raise ConfigurationError(f"{name} must be a number") from error


def _optional_environment_float(name: str) -> float | None:
	value = os.getenv(name)
	if value is None or not value.strip():
		return None
	try:
		return float(value)
	except ValueError as error:
		raise ConfigurationError(f"{name} must be a number") from error


@dataclass(frozen=True)
class Settings:
	app_name: str = "OmniAudit"
	environment: str = "development"
	log_level: str = "INFO"
	gemini_api_key: str | None = field(default=None, repr=False)
	langfuse_public_key: str | None = field(default=None, repr=False)
	langfuse_secret_key: str | None = field(default=None, repr=False)
	langfuse_host: str = "https://cloud.langfuse.com"
	gemini_embedding_model: str = "gemini-embedding-001"
	rag_chunk_size: int = 1000
	rag_chunk_overlap: int = 200
	rag_top_k: int = 5
	rag_embedding_batch_size: int = 32
	rag_min_similarity: float | None = None
	pdf_max_size_mb: float = 25.0
	pdf_max_pages: int = 500
	embedding_request_timeout_seconds: float = 30.0
	embedding_retry_limit: int = 3

	def __post_init__(self) -> None:
		if not self.gemini_embedding_model.strip():
			raise ConfigurationError("GEMINI_EMBEDDING_MODEL must not be empty")
		if self.rag_chunk_size <= 0:
			raise ConfigurationError("RAG_CHUNK_SIZE must be greater than zero")
		if not 0 <= self.rag_chunk_overlap < self.rag_chunk_size:
			raise ConfigurationError(
				"RAG_CHUNK_OVERLAP must be non-negative and smaller than RAG_CHUNK_SIZE"
			)
		if self.rag_top_k <= 0:
			raise ConfigurationError("RAG_TOP_K must be greater than zero")
		if self.rag_embedding_batch_size <= 0:
			raise ConfigurationError("RAG_EMBEDDING_BATCH_SIZE must be greater than zero")
		if self.pdf_max_size_mb <= 0:
			raise ConfigurationError("PDF_MAX_SIZE_MB must be greater than zero")
		if not math.isfinite(self.pdf_max_size_mb):
			raise ConfigurationError("PDF_MAX_SIZE_MB must be finite")
		if self.pdf_max_pages <= 0:
			raise ConfigurationError("PDF_MAX_PAGES must be greater than zero")
		if self.embedding_request_timeout_seconds <= 0:
			raise ConfigurationError("EMBEDDING_REQUEST_TIMEOUT_SECONDS must be greater than zero")
		if not math.isfinite(self.embedding_request_timeout_seconds):
			raise ConfigurationError("EMBEDDING_REQUEST_TIMEOUT_SECONDS must be finite")
		if self.embedding_retry_limit < 0:
			raise ConfigurationError("EMBEDDING_RETRY_LIMIT must be non-negative")
		if self.rag_min_similarity is not None:
			if not math.isfinite(self.rag_min_similarity) or not -1 <= self.rag_min_similarity <= 1:
				raise ConfigurationError("RAG_MIN_SIMILARITY must be finite and between -1 and 1")

	@classmethod
	def from_environment(cls) -> "Settings":
		"""Load settings from environment variables and the local .env file."""
		load_dotenv()
		return cls(
			app_name=os.getenv("APP_NAME", "OmniAudit"),
			environment=os.getenv("APP_ENV", "development"),
			log_level=os.getenv("LOG_LEVEL", "INFO"),
			gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
			langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY") or None,
			langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY") or None,
			langfuse_host=os.getenv(
				"LANGFUSE_HOST", "https://cloud.langfuse.com"
			),
			gemini_embedding_model=os.getenv(
				"GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
			),
			rag_chunk_size=_environment_int("RAG_CHUNK_SIZE", 1000),
			rag_chunk_overlap=_environment_int("RAG_CHUNK_OVERLAP", 200),
			rag_top_k=_environment_int("RAG_TOP_K", 5),
			rag_embedding_batch_size=_environment_int(
				"RAG_EMBEDDING_BATCH_SIZE", 32
			),
			rag_min_similarity=_optional_environment_float("RAG_MIN_SIMILARITY"),
			pdf_max_size_mb=_environment_float("PDF_MAX_SIZE_MB", 25.0),
			pdf_max_pages=_environment_int("PDF_MAX_PAGES", 500),
			embedding_request_timeout_seconds=_environment_float(
				"EMBEDDING_REQUEST_TIMEOUT_SECONDS", 30.0
			),
			embedding_retry_limit=_environment_int("EMBEDDING_RETRY_LIMIT", 3),
		)

	def require_gemini_api_key(self) -> str:
		"""Return the Gemini key or fail when a Gemini-backed service starts."""
		if not self.gemini_api_key:
			raise ConfigurationError("GEMINI_API_KEY is required for Gemini services")
		return self.gemini_api_key

	def require_langfuse_credentials(self) -> tuple[str, str]:
		"""Return Langfuse keys or fail when tracing is enabled."""
		if not self.langfuse_public_key or not self.langfuse_secret_key:
			raise ConfigurationError(
				"LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are required "
				"for Langfuse tracing"
			)
		return self.langfuse_public_key, self.langfuse_secret_key


settings = Settings.from_environment()
