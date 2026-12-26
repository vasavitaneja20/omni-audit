"""Optional privacy-preserving Langfuse tracing using explicit observations only."""

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
import logging
import threading
import time
from types import TracebackType
from typing import Any, Iterator

from app.config import Settings, settings


logger = logging.getLogger(__name__)

_ALLOWED_METADATA_KEYS = frozenset(
        {
                "audit_id",
                "operation",
                "model",
                "file_type",
                "status",
                "retry_count",
                "error_category",
                "duration_ms",
                "page_count",
                "chunk_count",
                "embedding_count",
                "query_count",
                "result_count",
                "top_k",
                "finding_count",
                "score",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "batch_size",
                "dimensions",
        }
)


def _safe_metadata(values: Mapping[str, Any] | None) -> dict[str, str | int | float | bool]:
        if not isinstance(values, Mapping):
                return {}
        return {
                key: value
                for key, value in values.items()
                if key in _ALLOWED_METADATA_KEYS
                and isinstance(value, (str, int, float, bool))
                and not isinstance(value, complex)
        }


def _mask_langfuse_data(*, data: Any, **_kwargs: Any) -> Any:
        """Keep only explicitly allowlisted scalar metadata; drop all other payloads."""
        if isinstance(data, Mapping):
                return _safe_metadata(data)
        return None


def _error_category(error: BaseException) -> str:
        name = type(error).__name__.casefold()
        if "timeout" in name or "deadline" in name:
                return "timeout"
        if "connection" in name or "network" in name or "connect" in name:
                return "network_error"
        if type(error).__module__.startswith("google.genai"):
                return "provider_error"
        return "operation_error"


def extract_usage_details(usage_metadata: Any) -> dict[str, int]:
        """Map only provider-reported token fields; absent fields remain absent."""
        if usage_metadata is None:
                return {}
        aliases = {
                "input_tokens": ("prompt_token_count", "input_token_count"),
                "output_tokens": ("candidates_token_count", "output_token_count"),
                "total_tokens": ("total_token_count", "total_tokens"),
        }
        result: dict[str, int] = {}
        for target, candidates in aliases.items():
                for candidate in candidates:
                        if isinstance(usage_metadata, Mapping):
                                value = usage_metadata.get(candidate)
                        else:
                                value = getattr(usage_metadata, candidate, None)
                        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                                result[target] = value
                                break
        return result


class _NoopObservation:
        available = False

        def update_metadata(self, **_metadata: Any) -> None:
                return None

        def set_usage(self, _usage_metadata: Any) -> None:
                return None

        def set_error(self, _error: BaseException) -> None:
                return None


class _SafeObservation:
        available = True

        def __init__(self, observation: Any) -> None:
                self._observation = observation

        def update_metadata(self, **metadata: Any) -> None:
                safe = _safe_metadata(metadata)
                if not safe:
                        return
                try:
                        self._observation.update(metadata=safe)
                except Exception:
                        logger.debug("Langfuse metadata update failed")

        def set_usage(self, usage_metadata: Any) -> None:
                usage = extract_usage_details(usage_metadata)
                if not usage:
                        return
                try:
                        self._observation.update(usage_details=usage)
                except Exception:
                        logger.debug("Langfuse usage update failed")

        def set_error(self, error: BaseException) -> None:
                try:
                        self._observation.update(
                                level="ERROR",
                                status_message=_error_category(error),
                        )
                except Exception:
                        logger.debug("Langfuse status update failed")


@dataclass(frozen=True)
class AuditTrace:
        trace_id: str | None
        _observation: _SafeObservation | _NoopObservation

        def update(self, **metadata: Any) -> None:
                self._observation.update_metadata(**metadata)


class ObservabilityService:
        """One lazy client with context-isolated trace and child observations."""

        def __init__(self, config: Settings = settings) -> None:
                self.config = config
                self._client: Any | None = None
                self._initialization_failed = False
                self._shutdown = False
                self._lock = threading.Lock()
                self._active_trace_id: ContextVar[str | None] = ContextVar(
                        f"omniaudit_trace_id_{id(self)}", default=None
                )

        def _get_client(self) -> Any | None:
                if not self.config.langfuse_enabled or self._shutdown or self._initialization_failed:
                        return None
                if not self.config.langfuse_public_key or not self.config.langfuse_secret_key:
                        return None
                if self._client is not None:
                        return self._client
                with self._lock:
                        if self._client is not None:
                                return self._client
                        if self._initialization_failed or self._shutdown:
                                return None
                        try:
                                from langfuse import Langfuse

                                self._client = Langfuse(
                                        public_key=self.config.langfuse_public_key,
                                        secret_key=self.config.langfuse_secret_key,
                                        host=self.config.langfuse_host,
                                        tracing_enabled=True,
                                        mask=_mask_langfuse_data,
                                        should_export_span=lambda span: span.name.startswith("omniaudit."),
                                )
                        except Exception:
                                self._initialization_failed = True
                                logger.warning("Langfuse initialization failed; tracing is disabled")
                                return None
                return self._client

        @contextmanager
        def _observation(
                self,
                *,
                name: str,
                as_type: str = "span",
                metadata: Mapping[str, Any] | None = None,
                model: str | None = None,
                trace_context: Mapping[str, str] | None = None,
        ) -> Iterator[_SafeObservation | _NoopObservation]:
                client = self._get_client()
                if client is None:
                        yield _NoopObservation()
                        return
                if trace_context is None and self._active_trace_id.get() is None:
                        yield _NoopObservation()
                        return
                try:
                        manager = client.start_as_current_observation(
                                name=f"omniaudit.{name}",
                                as_type=as_type,
                                metadata=_safe_metadata(metadata),
                                model=model,
                                trace_context=trace_context,
                        )
                        observation = manager.__enter__()
                except Exception:
                        logger.debug("Langfuse observation start failed")
                        yield _NoopObservation()
                        return
                # Keep application exceptions outside the SDK context manager so it cannot
                # automatically serialize an exception message or traceback.
                pending_error: tuple[BaseException, TracebackType | None] | None = None
                safe_observation = _SafeObservation(observation)
                started_at = time.perf_counter()
                try:
                        yield safe_observation
                except BaseException as error:
                        safe_observation.set_error(error)
                        pending_error = error, error.__traceback__
                finally:
                        safe_observation.update_metadata(
                                duration_ms=round((time.perf_counter() - started_at) * 1000, 2)
                        )
                        try:
                                manager.__exit__(None, None, None)
                        except Exception:
                                logger.debug("Langfuse observation close failed")
                if pending_error is not None:
                        error, traceback = pending_error
                        raise error.with_traceback(traceback)

        @contextmanager
        def audit_trace(self, audit_id: str) -> Iterator[AuditTrace]:
                """Start a root trace keyed by this audit request's existing UUID."""
                client = self._get_client()
                if client is None:
                        yield AuditTrace(None, _NoopObservation())
                        return
                try:
                        trace_id = client.create_trace_id()
                except Exception:
                        logger.debug("Langfuse trace ID creation failed")
                        yield AuditTrace(None, _NoopObservation())
                        return
                with self._observation(
                        name="audit",
                        metadata={"audit_id": audit_id, "operation": "audit"},
                        trace_context={"trace_id": trace_id},
                ) as root:
                        if not root.available:
                                yield AuditTrace(None, root)
                                return
                        try:
                                current_trace_id = client.get_current_trace_id() or trace_id
                        except Exception:
                                current_trace_id = trace_id
                        token: Token[str | None] = self._active_trace_id.set(current_trace_id)
                        try:
                                yield AuditTrace(current_trace_id, root)
                        finally:
                                self._active_trace_id.reset(token)

        @contextmanager
        def span(
                self,
                name: str,
                *,
                metadata: Mapping[str, Any] | None = None,
        ) -> Iterator[_SafeObservation | _NoopObservation]:
                with self._observation(name=name, metadata=metadata) as observation:
                        yield observation

        @contextmanager
        def generation(
                self,
                name: str,
                *,
                model: str,
                operation: str,
                retry_count: int,
                metadata: Mapping[str, Any] | None = None,
        ) -> Iterator[_SafeObservation | _NoopObservation]:
                span_metadata = dict(metadata or {})
                span_metadata.update(
                        {"operation": operation, "model": model, "retry_count": retry_count}
                )
                with self._observation(
                        name=name,
                        as_type=(
                                "embedding"
                                if operation in {"embedding", "retrieval_document", "retrieval_query"}
                                else "generation"
                        ),
                        model=model,
                        metadata=span_metadata,
                ) as observation:
                        yield observation

        def current_trace_id(self) -> str | None:
                return self._active_trace_id.get()

        def shutdown(self) -> None:
                """Flush once and shut down the reusable client during application lifespan."""
                with self._lock:
                        client = self._client
                        self._client = None
                        self._shutdown = client is not None
                if client is None:
                        return
                try:
                        client.flush()
                except Exception:
                        logger.warning("Langfuse flush failed during shutdown")
                try:
                        client.shutdown()
                except Exception:
                        logger.warning("Langfuse shutdown failed")
                finally:
                        with self._lock:
                                self._shutdown = False


observability = ObservabilityService()
