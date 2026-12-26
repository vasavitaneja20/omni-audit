"""FastAPI application entry point and public compliance audit endpoints."""

import asyncio
from collections import Counter
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import queue
import re
import tempfile
import time
from typing import Any
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agents import AuditState, run_compliance_audit
from app.config import ConfigurationError, settings
from app.models.api_schemas import (
	APIEvidence,
	APIFinding,
	AuditAPIResponse,
	AuditStatistics,
)
from app.models.schemas import AuditReport, ComplianceStatus, VisualFinding
from app.rag import EmbeddingError, RAGError
from app.services.document_service import DocumentProcessingError
from app.services.observability_service import AuditTrace, observability
from app.services.report_service import ReportServiceError
from app.services.vision_service import VisionInputError, VisionServiceError
from app.utils.file_handler import (
	InvalidUploadError,
	OversizedUploadError,
	UnsupportedUploadError,
	UploadHandlingError,
	UploadStorageError,
	save_upload,
)


APP_VERSION = "0.1.0"
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
	try:
		yield
	finally:
		await run_in_threadpool(observability.shutdown)


app = FastAPI(
	title=settings.app_name,
	version=APP_VERSION,
	description="Policy-grounded visual compliance audit API.",
	lifespan=lifespan,
)
app.add_middleware(
	CORSMiddleware,
	allow_origins=list(settings.api_cors_origins),
	allow_credentials=False,
	allow_methods=["GET", "POST"],
	allow_headers=["Content-Type"],
)
app.state.audit_slots = queue.Queue(maxsize=settings.api_max_concurrent_audits)
for _ in range(settings.api_max_concurrent_audits):
	app.state.audit_slots.put_nowait(object())


def _error_response(
	request: Request,
	*,
	status_code: int,
	code: str,
	message: str,
) -> JSONResponse:
	return JSONResponse(
		status_code=status_code,
		content={
			"error": {
				"code": code,
				"message": message,
				"audit_id": getattr(request.state, "audit_id", None),
			}
		},
	)


def _caused_by_timeout(error: BaseException) -> bool:
	seen: set[int] = set()
	current: BaseException | None = error
	while current is not None and id(current) not in seen:
		seen.add(id(current))
		if isinstance(current, (TimeoutError, httpx.TimeoutException)):
			return True
		if type(current).__name__ in {"DeadlineExceeded", "ReadTimeout", "ConnectTimeout"}:
			return True
		current = current.__cause__ or current.__context__
	return False


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
	request: Request, _error: RequestValidationError
) -> JSONResponse:
	return _error_response(
		request,
		status_code=422,
		code="request_validation_error",
		message="Request is missing required fields or contains invalid values.",
	)


@app.exception_handler(StarletteHTTPException)
async def handle_http_exception(
	request: Request, error: StarletteHTTPException
) -> JSONResponse:
	status_code = error.status_code if error.status_code in {400, 404, 413, 415, 422, 503} else 500
	message_by_status = {
		400: "Request is malformed.",
		404: "Resource was not found.",
		413: "Uploaded file exceeds its configured size limit.",
		415: "Uploaded media type is not supported.",
		422: "Request is missing required fields or contains invalid values.",
		503: "Audit service is temporarily unavailable.",
	}
	return _error_response(
		request,
		status_code=status_code,
		code="http_error" if status_code != 500 else "internal_error",
		message=message_by_status.get(status_code, "An internal error occurred."),
	)


@app.exception_handler(Exception)
async def handle_application_exception(request: Request, error: Exception) -> JSONResponse:
	if isinstance(error, OversizedUploadError):
		status_code, code, message = 413, "upload_too_large", "Uploaded file exceeds its configured size limit."
	elif isinstance(error, UnsupportedUploadError):
		status_code, code, message = 415, "unsupported_media", "Uploaded media type is not supported."
	elif isinstance(error, (InvalidUploadError, UploadHandlingError, DocumentProcessingError, VisionInputError)):
		status_code, code, message = 400, "invalid_input", "Uploaded file is malformed or does not match its declared file type."
	elif isinstance(error, ConfigurationError):
		status_code, code, message = 503, "service_unavailable", "Required audit service configuration is unavailable."
	elif _caused_by_timeout(error):
		status_code, code, message = 504, "upstream_timeout", "An upstream audit service timed out."
	elif isinstance(error, (VisionServiceError, ReportServiceError, RAGError)):
		status_code, code, message = 502, "upstream_error", "An upstream audit service failed to process the request."
	elif isinstance(error, UploadStorageError):
		status_code, code, message = 500, "internal_error", "The uploaded files could not be processed."
	else:
		status_code, code, message = 500, "internal_error", "An internal error occurred."
	logger.error("API request failed with %s", type(error).__name__)
	return _error_response(request, status_code=status_code, code=code, message=message)


@app.get("/", tags=["service"])
async def root() -> dict[str, str]:
	return {"app_name": settings.app_name, "version": APP_VERSION}


@app.get("/health", tags=["service"])
async def health() -> dict[str, str]:
	return {"status": "healthy"}


def _public_text(value: str, temp_directory: Path, internal_filename: str, display_filename: str) -> str:
	text = value.replace(str(temp_directory), "[temporary-file]")
	text = text.replace(str(temp_directory.resolve()), "[temporary-file]")
	text = text.replace(internal_filename, display_filename)
	for secret in (
		settings.gemini_api_key,
		settings.langfuse_public_key,
		settings.langfuse_secret_key,
	):
		if secret:
			text = text.replace(secret, "[REDACTED]")
	text = re.sub(r"(?i)\b[A-Z]:\\(?:[^\\\s]+\\)*[^\\\s]*", "[REDACTED_PATH]", text)
	text = re.sub(
		r"(?<![\w:/])/(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+",
		"[REDACTED_PATH]",
		text,
	)
	return text


def _build_api_response(
	state: AuditState,
	*,
	audit_id: str,
	execution_time_seconds: float,
	policy_display_filename: str,
	policy_internal_filename: str,
	temp_directory: Path,
	trace_id: str | None,
) -> AuditAPIResponse:
	report = state.get("final_report")
	visual_findings = state.get("visual_findings", [])
	if not isinstance(report, AuditReport):
		raise ReportServiceError("Audit graph did not return a valid report")
	visual_by_id: dict[str, VisualFinding] = {}
	for visual_finding in visual_findings:
		if visual_finding.finding_id in visual_by_id:
			raise ReportServiceError("Audit graph returned duplicate visual finding IDs")
		visual_by_id[visual_finding.finding_id] = visual_finding

	compliance_by_id = {}
	for compliance_finding in report.findings:
		finding_id = compliance_finding.visual_finding_id
		if finding_id in compliance_by_id or finding_id not in visual_by_id:
			raise ReportServiceError("Audit report contains invalid finding associations")
		compliance_by_id[finding_id] = compliance_finding
	if set(compliance_by_id) != set(visual_by_id):
		raise ReportServiceError("Audit report is missing visual finding associations")

	api_findings: list[APIFinding] = []
	severity_counts: Counter[str] = Counter()
	status_counts: Counter[str] = Counter()
	for finding_id, compliance_finding in compliance_by_id.items():
		visual_finding = visual_by_id[finding_id]
		severity_counts[visual_finding.severity.value] += 1
		status_counts[compliance_finding.status.value] += 1
		policy_evidence = [
			APIEvidence(
				source=policy_display_filename,
				page=clause.page,
				chunk_id=clause.chunk_id,
				similarity_score=clause.similarity_score,
				text=_public_text(
					clause.text,
					temp_directory,
					policy_internal_filename,
					policy_display_filename,
				),
			)
			for clause in compliance_finding.policy_evidence
		]
		api_findings.append(
			APIFinding(
				finding_id=finding_id,
				title=_public_text(visual_finding.title, temp_directory, policy_internal_filename, policy_display_filename),
				category=_public_text(visual_finding.category, temp_directory, policy_internal_filename, policy_display_filename),
				severity=visual_finding.severity,
				status=compliance_finding.status,
				visual_evidence=_public_text(visual_finding.visual_evidence, temp_directory, policy_internal_filename, policy_display_filename),
				location=(
					_public_text(visual_finding.location, temp_directory, policy_internal_filename, policy_display_filename)
					if visual_finding.location
					else None
				),
				timestamp=visual_finding.frame_timestamp,
				reasoning=(
					_public_text(compliance_finding.reasoning, temp_directory, policy_internal_filename, policy_display_filename)
					if compliance_finding.reasoning
					else None
				),
				remediation=(
					_public_text(compliance_finding.remediation, temp_directory, policy_internal_filename, policy_display_filename)
					if compliance_finding.remediation
					else None
				),
				policy_evidence=policy_evidence,
			)
		)

	markdown = state.get("report_markdown", "")
	return AuditAPIResponse(
		audit_id=audit_id,
		execution_time_seconds=max(0.0, execution_time_seconds),
		framework_matches=[
			_public_text(match, temp_directory, policy_internal_filename, policy_display_filename)
			for match in report.framework_matches
		],
		compliance_score=report.compliance_score,
		summary=_public_text(report.summary, temp_directory, policy_internal_filename, policy_display_filename),
		statistics=AuditStatistics(
			total_findings=len(api_findings),
			non_compliant=status_counts[ComplianceStatus.non_compliant.value],
			compliant=status_counts[ComplianceStatus.compliant.value],
			insufficient_evidence=status_counts[ComplianceStatus.insufficient_evidence.value],
			critical=severity_counts["critical"],
			high=severity_counts["high"],
			medium=severity_counts["medium"],
			low=severity_counts["low"],
		),
		findings=api_findings,
		recommendations=[
			_public_text(value, temp_directory, policy_internal_filename, policy_display_filename)
			for value in report.recommendations
		],
		report_markdown=_public_text(
			markdown, temp_directory, policy_internal_filename, policy_display_filename
		),
		trace_id=trace_id,
	)


@app.post("/v1/audit", response_model=AuditAPIResponse, tags=["audit"])
async def create_audit(
	request: Request,
	policy_doc: UploadFile,
	ui_asset: UploadFile,
) -> AuditAPIResponse:
	audit_id = str(uuid4())
	request.state.audit_id = audit_id
	with observability.audit_trace(audit_id) as trace:
		return await _execute_audit_request(
			request,
			policy_doc,
			ui_asset,
			audit_id=audit_id,
			trace=trace,
		)


async def _execute_audit_request(
	request: Request,
	policy_doc: UploadFile,
	ui_asset: UploadFile,
	*,
	audit_id: str,
	trace: AuditTrace,
) -> AuditAPIResponse:
	audit_slots: queue.Queue[object] = request.app.state.audit_slots
	try:
		try:
			slot = audit_slots.get_nowait()
		except queue.Empty:
			return _error_response(
				request,
				status_code=503,
				code="audit_capacity_exceeded",
				message="Audit capacity is currently full; retry later.",
			)
		with tempfile.TemporaryDirectory(prefix="omniaudit-audit-") as temp_name:
			temp_directory = Path(temp_name)
			with observability.span(
				"upload_validation",
				metadata={"operation": "upload_validation"},
			):
				policy_upload = await save_upload(
					policy_doc, temp_directory, kind="policy", config=settings
				)
				ui_upload = await save_upload(
					ui_asset, temp_directory, kind="ui", config=settings
				)
			started_at = time.perf_counter()
			with observability.span(
				"audit_graph_execution",
				metadata={"operation": "audit_graph_execution"},
			):
				state = await run_in_threadpool(
					run_compliance_audit,
					str(policy_upload.path),
					str(ui_upload.path),
				)
			execution_time = time.perf_counter() - started_at
			with observability.span(
				"response_serialization",
				metadata={"operation": "response_serialization"},
			):
				response = _build_api_response(
					state,
					audit_id=audit_id,
					execution_time_seconds=execution_time,
					policy_display_filename=policy_upload.display_filename,
					policy_internal_filename=policy_upload.path.name,
					temp_directory=temp_directory,
					trace_id=trace.trace_id,
				)
				response.model_dump(mode="json")
		trace.update(
			status="completed",
			duration_ms=round(execution_time * 1000, 2),
			finding_count=response.statistics.total_findings,
			score=response.compliance_score,
		)
		return response
	finally:
		audit_slots.put_nowait(slot) if "slot" in locals() else None
		await asyncio.gather(policy_doc.close(), ui_asset.close())
