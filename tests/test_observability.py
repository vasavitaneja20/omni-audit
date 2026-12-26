import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, Token
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import uuid
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.config import Settings
from app.models.schemas import AuditReport, RetrievedClause, Severity, VisualFinding
from app.rag import GeminiEmbeddingService
from app.services import report_service as report_service_module
from app.services import vision_service as vision_service_module
from app.services.report_service import ComplianceReportService
from app.services.observability_service import (
	ObservabilityService,
	_error_category,
	_mask_langfuse_data,
	extract_usage_details,
)
from app.services.vision_service import VisionService
from app.utils.file_handler import SavedUpload


@dataclass
class _FakeSpan:
	client: "_FakeLangfuseClient"
	name: str
	trace_id: str
	parent_id: str | None
	metadata: dict[str, Any]
	kwargs: dict[str, Any]
	updates: list[dict[str, Any]]
	_id: str
	_token: Token["_FakeSpan | None"] | None = None

	def __enter__(self) -> "_FakeSpan":
		self._token = self.client.current.set(self)
		return self

	def __exit__(self, _type, _value, _traceback) -> None:
		if self._token is not None:
			self.client.current.reset(self._token)

	@property
	def id(self) -> str:
		return self._id

	def update(self, **values: Any) -> None:
		if self.client.fail_updates:
			raise RuntimeError("mock telemetry failure")
		self.updates.append(values)


class _FakeLangfuseClient:
	def __init__(self, *, fail_start: bool = False, fail_updates: bool = False) -> None:
		self.current: ContextVar[_FakeSpan | None] = ContextVar(
			f"fake_langfuse_context_{id(self)}", default=None
		)
		self.fail_start = fail_start
		self.fail_updates = fail_updates
		self.observations: list[_FakeSpan] = []
		self.flush_calls = 0
		self.shutdown_calls = 0

	def create_trace_id(self) -> str:
		return uuid.uuid4().hex

	def get_current_trace_id(self) -> str | None:
		span = self.current.get()
		return span.trace_id if span else None

	def start_as_current_observation(self, **kwargs: Any) -> _FakeSpan:
		if self.fail_start:
			raise RuntimeError("mock start failure")
		parent = self.current.get()
		trace_context = kwargs.get("trace_context") or {}
		trace_id = trace_context.get("trace_id") or (parent.trace_id if parent else "")
		span = _FakeSpan(
			client=self,
			name=kwargs["name"],
			trace_id=trace_id,
			parent_id=parent.id if parent else None,
			metadata=kwargs.get("metadata") or {},
			kwargs=kwargs,
			updates=[],
			_id=f"span-{len(self.observations) + 1}",
		)
		self.observations.append(span)
		return span

	def flush(self) -> None:
		self.flush_calls += 1

	def shutdown(self) -> None:
		self.shutdown_calls += 1


def _settings(*, enabled: bool = True, credentials: bool = True) -> Settings:
	return Settings(
		langfuse_enabled=enabled,
		langfuse_public_key="public-test" if credentials else None,
		langfuse_secret_key="secret-test" if credentials else None,
	)


def _service_with_fake(monkeypatch, fake: _FakeLangfuseClient) -> ObservabilityService:
	monkeypatch.setattr("langfuse.Langfuse", lambda **_kwargs: fake)
	return ObservabilityService(_settings())


def test_disabled_tracing_and_missing_credentials_do_not_initialize(
	monkeypatch,
) -> None:
	constructor = SimpleNamespace(calls=0)

	def create_client(**_kwargs):
		constructor.calls += 1
		raise AssertionError("disabled tracing must not initialize")

	monkeypatch.setattr("langfuse.Langfuse", create_client)
	for config in (_settings(enabled=False), _settings(credentials=False)):
		service = ObservabilityService(config)
		with service.audit_trace("audit-1") as trace:
			with service.span("ignored"):
				pass
		assert trace.trace_id is None
	assert constructor.calls == 0


def test_initialization_and_telemetry_failures_are_isolated(monkeypatch) -> None:
	def fail_initialize(**_kwargs):
		raise RuntimeError("credential detail must not escape")

	monkeypatch.setattr("langfuse.Langfuse", fail_initialize)
	service = ObservabilityService(_settings())
	with service.audit_trace("audit-1") as trace:
		assert trace.trace_id is None

	failing_start = _FakeLangfuseClient(fail_start=True)
	service = _service_with_fake(monkeypatch, failing_start)
	with service.audit_trace("audit-2") as trace:
		assert trace.trace_id is None

	failing_update = _FakeLangfuseClient(fail_updates=True)
	service = _service_with_fake(monkeypatch, failing_update)
	with service.audit_trace("audit-3") as trace:
		trace.update(status="completed")
		with service.span("safe_child"):
			pass


def test_trace_id_parenting_and_concurrent_context_isolation(monkeypatch) -> None:
	fake = _FakeLangfuseClient()
	service = _service_with_fake(monkeypatch, fake)

	def create_nested_trace(audit_id: str) -> tuple[str | None, str | None]:
		with service.audit_trace(audit_id) as root:
			with service.span("document_ingestion", metadata={"operation": "document_ingestion"}):
				return root.trace_id, service.current_trace_id()

	with ThreadPoolExecutor(max_workers=2) as executor:
		results = list(executor.map(create_nested_trace, ["audit-a", "audit-b"]))

	assert results[0][0] == results[0][1]
	assert results[1][0] == results[1][1]
	assert results[0][0] != results[1][0]
	assert len(fake.observations) == 4
	span_by_id = {span.id: span for span in fake.observations}
	root_by_trace = {
		span.trace_id: span for span in fake.observations if span.parent_id is None
	}
	for child in (span for span in fake.observations if span.parent_id is not None):
		assert child.parent_id == root_by_trace[child.trace_id].id
		assert child.parent_id in span_by_id


def test_usage_extraction_uses_only_available_provider_metadata() -> None:
	usage = SimpleNamespace(
		prompt_token_count=23,
		candidates_token_count=8,
		total_token_count=31,
	)
	assert extract_usage_details(usage) == {
		"input_tokens": 23,
		"output_tokens": 8,
		"total_tokens": 31,
	}
	assert extract_usage_details(None) == {}
	assert extract_usage_details(SimpleNamespace(prompt_token_count=None)) == {}
	assert extract_usage_details({"total_token_count": 0}) == {"total_tokens": 0}


def test_sensitive_payload_and_exception_text_are_never_recorded(monkeypatch) -> None:
	fake = _FakeLangfuseClient()
	service = _service_with_fake(monkeypatch, fake)
	secret_prompt = "PRIVATE POLICY TEXT and customer@example.com"
	with service.audit_trace("audit-safe") as trace:
		with service.generation(
			"model_call",
			model="gemini-2.5-flash",
			operation="report_generation",
			retry_count=0,
		) as generation:
			generation.set_usage({"prompt_token_count": 4})
			try:
				raise RuntimeError(secret_prompt)
			except RuntimeError as error:
				generation.set_error(error)
			trace.update(status="failed", error_category=_error_category(error))

	serialized_updates = repr([span.kwargs | {"updates": span.updates} for span in fake.observations])
	assert secret_prompt not in serialized_updates
	assert "customer@example.com" not in serialized_updates
	assert "input" not in fake.observations[1].kwargs
	assert "output" not in fake.observations[1].kwargs
	assert any(
		update.get("status_message") == "operation_error"
		for update in fake.observations[1].updates
	)
	assert _mask_langfuse_data(data={"prompt": secret_prompt, "audit_id": "safe-id"}) == {
		"audit_id": "safe-id"
	}


def test_mocked_gemini_embedding_usage_is_reported_without_text(monkeypatch) -> None:
	fake_langfuse = _FakeLangfuseClient()
	service = _service_with_fake(monkeypatch, fake_langfuse)
	monkeypatch.setattr("app.rag.observability", service)

	class MockGemini:
		class Models:
			def embed_content(self, **_kwargs):
				return SimpleNamespace(
					embeddings=[SimpleNamespace(values=[1.0, 0.0])],
					usage_metadata=SimpleNamespace(prompt_token_count=12, total_token_count=12),
				)

		models = Models()

	embedding_service = GeminiEmbeddingService(_settings(), client=MockGemini())
	with service.audit_trace("audit-embedding"):
		embedding_service.generate_query_embedding("secret search phrase")

	generation = next(span for span in fake_langfuse.observations if span.name.endswith("embedding_request"))
	assert generation.kwargs["as_type"] == "embedding"
	usage_update = next(update for update in generation.updates if "usage_details" in update)
	assert usage_update["usage_details"] == {
		"input_tokens": 12,
		"total_tokens": 12,
	}
	assert "secret search phrase" not in repr(generation.kwargs)


def test_mocked_gemini_vision_and_report_calls_capture_provider_usage(
	monkeypatch, tmp_path: Path
) -> None:
	fake_langfuse = _FakeLangfuseClient()
	service = _service_with_fake(monkeypatch, fake_langfuse)
	monkeypatch.setattr(vision_service_module, "observability", service)
	monkeypatch.setattr(report_service_module, "observability", service)
	image_path = tmp_path / "screen.png"
	Image.new("RGB", (8, 8), color="white").save(image_path, format="PNG")

	class FakeGemini:
		def __init__(self, text: str, usage: Any) -> None:
			self.models = self
			self.text = text
			self.usage = usage
			self.calls = []

		def generate_content(self, **kwargs):
			self.calls.append(kwargs)
			return SimpleNamespace(text=self.text, usage_metadata=self.usage)

	vision_client = FakeGemini(
		'{"findings": []}',
		SimpleNamespace(prompt_token_count=90, candidates_token_count=2, total_token_count=92),
	)
	vision = VisionService(_settings(), client=vision_client)

	visual = VisualFinding(
		finding_id="visual-1",
		category="privacy",
		title="Visible personal data",
		description="A value is visible.",
		severity=Severity.high,
		visual_evidence="A field displays text.",
	)
	clause = RetrievedClause(
		rank=1,
		text="Mask personal data.",
		source="policy.pdf",
		page=1,
		chunk_id="policy-p1-c1",
		similarity_score=0.8,
	)
	report_client = FakeGemini(
		json.dumps(
			{
				"summary": "Evidence assessed.",
				"findings": [
					{
						"visual_finding_id": "visual-1",
						"policy_chunk_ids": ["policy-p1-c1"],
						"status": "non_compliant",
						"reasoning": "The value is not masked.",
						"remediation": "Mask the value.",
					}
				],
				"framework_matches": [],
				"recommendations": [],
			}
		),
		SimpleNamespace(prompt_token_count=120, candidates_token_count=18, total_token_count=138),
	)
	report_service = ComplianceReportService(_settings(), client=report_client)

	with service.audit_trace("audit-models"):
		vision.analyze_asset(image_path)
		report_service.generate_report([visual], {visual.finding_id: [clause]})

	model_spans = [span for span in fake_langfuse.observations if span.kwargs.get("as_type") in {"generation", "embedding"}]
	assert len(model_spans) == 2
	vision_usage = next(update["usage_details"] for update in model_spans[0].updates if "usage_details" in update)
	report_usage = next(update["usage_details"] for update in model_spans[1].updates if "usage_details" in update)
	assert vision_usage["input_tokens"] == 90
	assert report_usage["output_tokens"] == 18
	assert all("input" not in span.kwargs and "output" not in span.kwargs for span in model_spans)
	assert "A field displays text." not in repr([span.kwargs for span in model_spans])


def test_api_returns_actual_trace_id(monkeypatch) -> None:
	fake = _FakeLangfuseClient()
	service = _service_with_fake(monkeypatch, fake)
	monkeypatch.setattr(main, "observability", service)
	thread_trace_ids: list[str | None] = []
	monkeypatch.setattr(
		main,
		"save_upload",
		lambda upload, directory, *, kind, config: _save_upload_for_test(
			upload, directory, kind
		),
	)
	def run_mocked_audit(*_args):
		thread_trace_ids.append(service.current_trace_id())
		return {
			"final_report": AuditReport(
				summary="No visual findings.", compliance_score=None
			),
			"visual_findings": [],
			"report_markdown": "# report\n",
		}

	monkeypatch.setattr(main, "run_compliance_audit", run_mocked_audit)

	with TestClient(main.app) as client:
		response = client.post(
			"/v1/audit",
			files={
				"policy_doc": ("policy.pdf", b"staged PDF"),
				"ui_asset": ("screen.png", b"staged image"),
			},
		)
	assert response.status_code == 200
	assert response.json()["trace_id"] == fake.observations[0].trace_id
	assert thread_trace_ids == [response.json()["trace_id"]]


async def _save_upload_for_test(upload, directory, kind):
	path = Path(directory) / ("policy.pdf" if kind == "policy" else "asset.png")
	path.write_bytes(b"temporary")
	return SavedUpload(path, upload.filename or path.name)


def test_pipeline_failure_propagates_and_cleanup_runs_inside_trace(monkeypatch) -> None:
	from app import agents

	fake = _FakeLangfuseClient()
	service = _service_with_fake(monkeypatch, fake)
	monkeypatch.setattr(agents, "observability", service)
	pipeline = SimpleNamespace(clear=lambda: setattr(pipeline, "cleared", True), cleared=False)
	monkeypatch.setattr(
		agents,
		"build_audit_graph",
		lambda **_kwargs: SimpleNamespace(
			invoke=lambda _state: (_ for _ in ()).throw(RuntimeError("private clause text"))
		),
	)

	def runner():
		with service.audit_trace("audit-failure"):
			try:
				agents.run_compliance_audit(
					"policy.pdf",
					"screen.png",
					pipeline_factory=lambda: pipeline,
					vision_service=object(),
					report_service=object(),
				)
			except RuntimeError:
				return
			raise AssertionError("audit failure should propagate")

	runner()
	assert pipeline.cleared is True
	assert "private clause text" not in repr([span.updates for span in fake.observations])


def test_client_flushes_and_shuts_down_once(monkeypatch) -> None:
	fake = _FakeLangfuseClient()
	service = _service_with_fake(monkeypatch, fake)
	with service.audit_trace("audit-shutdown"):
		pass
	service.shutdown()
	assert fake.flush_calls == 1
	assert fake.shutdown_calls == 1