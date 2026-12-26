"""Application settings and deferred service credential validation."""

from dataclasses import dataclass, field
import math
import os
from urllib.parse import urlsplit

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


def _environment_bool(name: str, default: bool) -> bool:
	value = os.getenv(name)
	if value is None:
		return default
	normalized = value.strip().casefold()
	if normalized in {"1", "true", "yes", "on"}:
		return True
	if normalized in {"0", "false", "no", "off"}:
		return False
	raise ConfigurationError(f"{name} must be a boolean value")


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
	gemini_vision_model: str = "gemini-2.5-flash"
	langfuse_enabled: bool = False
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
	vision_max_size_mb: float = 25.0
	vision_max_dimension: int = 2048
	vision_max_pixels: int = 40_000_000
	vision_max_frames: int = 5
	gemini_vision_max_output_tokens: int = 4096
	gemini_vision_timeout_seconds: float = 60.0
	gemini_vision_retry_limit: int = 2
	gemini_report_model: str = "gemini-2.5-flash"
	gemini_report_max_output_tokens: int = 4096
	gemini_report_timeout_seconds: float = 60.0
	gemini_report_retry_limit: int = 2
	report_max_context_chars: int = 12000
	report_max_clauses_per_finding: int = 3
	report_max_visual_findings: int = 50
	api_cors_origins: tuple[str, ...] = ("http://localhost:5173",)
	api_max_concurrent_audits: int = 2

	def __post_init__(self) -> None:
		if not math.isfinite(self.pdf_max_size_mb):
			raise ConfigurationError("PDF_MAX_SIZE_MB must be finite")
		if not self.gemini_embedding_model.strip():
			raise ConfigurationError("GEMINI_EMBEDDING_MODEL must not be empty")
		if not self.gemini_vision_model.strip():
			raise ConfigurationError("GEMINI_VISION_MODEL must not be empty")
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
		if not math.isfinite(self.vision_max_size_mb) or self.vision_max_size_mb <= 0:
			raise ConfigurationError("VISION_MAX_SIZE_MB must be finite and greater than zero")
		if self.vision_max_dimension <= 0:
			raise ConfigurationError("VISION_MAX_DIMENSION must be greater than zero")
		if self.vision_max_pixels <= 0:
			raise ConfigurationError("VISION_MAX_PIXELS must be greater than zero")
		if not 1 <= self.vision_max_frames <= 5:
			raise ConfigurationError("VISION_MAX_FRAMES must be between 1 and 5")
		if self.gemini_vision_max_output_tokens <= 0:
			raise ConfigurationError("GEMINI_VISION_MAX_OUTPUT_TOKENS must be greater than zero")
		if not math.isfinite(self.gemini_vision_timeout_seconds) or self.gemini_vision_timeout_seconds <= 0:
			raise ConfigurationError("GEMINI_VISION_TIMEOUT_SECONDS must be finite and greater than zero")
		if self.gemini_vision_retry_limit < 0:
			raise ConfigurationError("GEMINI_VISION_RETRY_LIMIT must be non-negative")
		if not self.gemini_report_model.strip():
			raise ConfigurationError("GEMINI_REPORT_MODEL must not be empty")
		if self.gemini_report_max_output_tokens <= 0:
			raise ConfigurationError("GEMINI_REPORT_MAX_OUTPUT_TOKENS must be greater than zero")
		if not math.isfinite(self.gemini_report_timeout_seconds) or self.gemini_report_timeout_seconds <= 0:
			raise ConfigurationError("GEMINI_REPORT_TIMEOUT_SECONDS must be finite and greater than zero")
		if self.gemini_report_retry_limit < 0:
			raise ConfigurationError("GEMINI_REPORT_RETRY_LIMIT must be non-negative")
		if self.report_max_context_chars <= 0:
			raise ConfigurationError("REPORT_MAX_CONTEXT_CHARS must be greater than zero")
		if self.report_max_clauses_per_finding <= 0:
			raise ConfigurationError("REPORT_MAX_CLAUSES_PER_FINDING must be greater than zero")
		if self.report_max_visual_findings <= 0:
			raise ConfigurationError("REPORT_MAX_VISUAL_FINDINGS must be greater than zero")
		if self.api_max_concurrent_audits <= 0:
			raise ConfigurationError("API_MAX_CONCURRENT_AUDITS must be greater than zero")
		if not self.api_cors_origins:
			raise ConfigurationError("API_CORS_ORIGINS must contain at least one explicit origin")
		for origin in self.api_cors_origins:
			parsed_origin = urlsplit(origin)
			if (
				origin == "*"
				or parsed_origin.scheme not in {"http", "https"}
				or not parsed_origin.netloc
				or parsed_origin.path
				or parsed_origin.query
				or parsed_origin.fragment
			):
				raise ConfigurationError("API_CORS_ORIGINS must contain explicit HTTP(S) origins")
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
			gemini_vision_model=os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash"),
			langfuse_enabled=_environment_bool("LANGFUSE_ENABLED", False),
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
			vision_max_size_mb=_environment_float("VISION_MAX_SIZE_MB", 25.0),
			vision_max_dimension=_environment_int("VISION_MAX_DIMENSION", 2048),
			vision_max_pixels=_environment_int("VISION_MAX_PIXELS", 40_000_000),
			vision_max_frames=_environment_int("VISION_MAX_FRAMES", 5),
			gemini_vision_max_output_tokens=_environment_int(
				"GEMINI_VISION_MAX_OUTPUT_TOKENS", 4096
			),
			gemini_vision_timeout_seconds=_environment_float(
				"GEMINI_VISION_TIMEOUT_SECONDS", 60.0
			),
			gemini_vision_retry_limit=_environment_int("GEMINI_VISION_RETRY_LIMIT", 2),
			gemini_report_model=os.getenv("GEMINI_REPORT_MODEL", "gemini-2.5-flash"),
			gemini_report_max_output_tokens=_environment_int(
				"GEMINI_REPORT_MAX_OUTPUT_TOKENS", 4096
			),
			gemini_report_timeout_seconds=_environment_float(
				"GEMINI_REPORT_TIMEOUT_SECONDS", 60.0
			),
			gemini_report_retry_limit=_environment_int("GEMINI_REPORT_RETRY_LIMIT", 2),
			report_max_context_chars=_environment_int("REPORT_MAX_CONTEXT_CHARS", 12000),
			report_max_clauses_per_finding=_environment_int(
				"REPORT_MAX_CLAUSES_PER_FINDING", 3
			),
			report_max_visual_findings=_environment_int("REPORT_MAX_VISUAL_FINDINGS", 50),
			api_cors_origins=tuple(
				origin.strip()
				for origin in os.getenv(
					"API_CORS_ORIGINS", "http://localhost:5173"
				).split(",")
				if origin.strip()
			),
			api_max_concurrent_audits=_environment_int("API_MAX_CONCURRENT_AUDITS", 2),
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
