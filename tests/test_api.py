from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfWriter

from app import main
from app.config import ConfigurationError, Settings
from app.models.schemas import (
	AuditReport,
	ComplianceFinding,
	ComplianceStatus,
	RetrievedClause,
	Severity,
	VisualFinding,
)
from app.services.report_service import ReportAPIError
from app.services.vision_service import VisualFrame, VisionService


def _pdf_bytes() -> bytes:
	buffer = BytesIO()
	writer = PdfWriter()
	writer.add_blank_page(width=612, height=792)
	writer.write(buffer)
	return buffer.getvalue()


def _image_bytes(image_format: str = "PNG") -> bytes:
	buffer = BytesIO()
	Image.new("RGB", (12, 8), color="white").save(buffer, format=image_format)
	return buffer.getvalue()


def _mock_audit(
	monkeypatch,
	*,
	fail: Exception | None = None,
	score: int | None = 85,
) -> list[tuple[Path, Path]]:
	observed_paths: list[tuple[Path, Path]] = []

	def run(pdf_path: str, ui_path: str) -> dict[str, Any]:
		policy_path = Path(pdf_path)
		asset_path = Path(ui_path)
		assert policy_path.is_file()
		assert asset_path.is_file()
		observed_paths.append((policy_path, asset_path))
		if fail is not None:
			raise fail
		visual = VisualFinding(
			finding_id="visual-1",
			category="privacy",
			title="Visible personal value",
			description="A value appears in the account field.",
			severity=Severity.high,
			visual_evidence="The account field contains visible text.",
			location="Account form",
			frame_timestamp=1.5,
		)
		clause = RetrievedClause(
			rank=1,
			text="Sensitive account values must be masked.",
			source=policy_path.name,
			page=2,
			chunk_id="policy-p2-c1",
			similarity_score=0.87,
			metadata={"internal": "must not be returned"},
		)
		report = AuditReport(
			summary="One visible finding was assessed.",
			framework_matches=[],
			compliance_score=score,
			findings=[
				ComplianceFinding(
					visual_finding_id=visual.finding_id,
					policy_evidence=[clause],
					status=ComplianceStatus.non_compliant,
					reasoning="The value is displayed rather than masked.",
					remediation="Mask the account value.",
				)
			],
			recommendations=["Review the account field."],
		)
		return {
			"pdf_path": pdf_path,
			"ui_path": ui_path,
			"visual_findings": [visual],
			"final_report": report,
			"report_markdown": f"# report\nsource: {policy_path.name}\n",
			"pdf_text": "private full document text must not appear",
		}

	monkeypatch.setattr(main, "run_compliance_audit", run)
	return observed_paths


def test_root_and_health_endpoints() -> None:
	with TestClient(main.app, raise_server_exceptions=False) as client:
		root = client.get("/")
		health = client.get("/health")

	assert root.status_code == 200
	assert root.json() == {"app_name": main.settings.app_name, "version": main.APP_VERSION}
	assert health.status_code == 200
	assert health.json() == {"status": "healthy"}


def test_successful_pdf_png_audit_maps_response_and_removes_temporary_files(
	monkeypatch,
) -> None:
	observed_paths = _mock_audit(monkeypatch)
	with TestClient(main.app, raise_server_exceptions=False) as client:
		response = client.post(
			"/v1/audit",
			files={
				"policy_doc": ("../../private-policy.pdf", _pdf_bytes(), "text/plain"),
				"ui_asset": ("screen.png", _image_bytes(), "application/octet-stream"),
			},
		)

	assert response.status_code == 200
	body = response.json()
	assert body["status"] == "completed"
	assert len(body["audit_id"]) == 36
	assert body["compliance_score"] == 85
	assert body["trace_id"] is None
	assert body["statistics"] == {
		"total_findings": 1,
		"non_compliant": 1,
		"compliant": 0,
		"insufficient_evidence": 0,
		"critical": 0,
		"high": 1,
		"medium": 0,
		"low": 0,
	}
	finding = body["findings"][0]
	assert finding["finding_id"] == "visual-1"
	assert finding["timestamp"] == 1.5
	assert finding["policy_evidence"][0]["source"] == "private-policy.pdf"
	assert finding["policy_evidence"][0]["page"] == 2
	assert "metadata" not in finding["policy_evidence"][0]
	assert "private full document text" not in response.text
	assert "omniaudit-audit-" not in response.text
	assert observed_paths
	assert all(not pdf.exists() and not image.exists() for pdf, image in observed_paths)


def test_successful_jpg_jpeg_and_mp4_audits(monkeypatch) -> None:
	_mock_audit(monkeypatch)
	monkeypatch.setattr(
		VisionService,
		"prepare_asset",
		lambda _self, _path: [VisualFrame(b"frame", "image/jpeg", 0.0)],
	)
	with TestClient(main.app, raise_server_exceptions=False) as client:
		jpeg_response = client.post(
			"/v1/audit",
			files={
				"policy_doc": ("policy.pdf", _pdf_bytes(), "application/pdf"),
				"ui_asset": ("screen.jpeg", _image_bytes("JPEG"), "image/jpeg"),
			},
		)
		jpg_response = client.post(
			"/v1/audit",
			files={
				"policy_doc": ("policy.pdf", _pdf_bytes(), "application/pdf"),
				"ui_asset": ("screen.jpg", _image_bytes("JPEG"), "image/jpeg"),
			},
		)
		mp4_response = client.post(
			"/v1/audit",
			files={
				"policy_doc": ("policy.pdf", _pdf_bytes(), "application/pdf"),
				"ui_asset": ("clip.mp4", b"\x00\x00\x00\x18ftypisom" + b"\0" * 32, "video/mp4"),
			},
		)

	assert jpeg_response.status_code == 200
	assert jpg_response.status_code == 200
	assert mp4_response.status_code == 200


def test_missing_empty_unsupported_and_disguised_uploads_are_rejected(monkeypatch) -> None:
	_mock_audit(monkeypatch)
	with TestClient(main.app, raise_server_exceptions=False) as client:
		missing = client.post("/v1/audit", files={"policy_doc": ("policy.pdf", _pdf_bytes())})
		empty = client.post(
			"/v1/audit",
			files={
				"policy_doc": ("policy.pdf", _pdf_bytes()),
				"ui_asset": ("empty.png", b"", "image/png"),
			},
		)
		unsupported = client.post(
			"/v1/audit",
			files={
				"policy_doc": ("policy.pdf", _pdf_bytes()),
				"ui_asset": ("screen.gif", b"GIF89a", "image/gif"),
			},
		)
		disguised = client.post(
			"/v1/audit",
			files={
				"policy_doc": ("policy.pdf", _pdf_bytes()),
				"ui_asset": ("screen.png", _image_bytes("JPEG"), "image/png"),
			},
		)
		malformed_pdf = client.post(
			"/v1/audit",
			files={
				"policy_doc": ("policy.pdf", b"not a PDF", "application/pdf"),
				"ui_asset": ("screen.png", _image_bytes(), "image/png"),
			},
		)

	assert missing.status_code == 422
	assert empty.status_code == 400
	assert unsupported.status_code == 415
	assert disguised.status_code == 400
	assert malformed_pdf.status_code == 400
	assert "error" in missing.json()


def test_oversized_upload_is_rejected_with_413(monkeypatch) -> None:
	_mock_audit(monkeypatch)
	monkeypatch.setattr(
		main,
		"settings",
		replace(main.settings, vision_max_size_mb=0.00001),
	)
	with TestClient(main.app, raise_server_exceptions=False) as client:
		response = client.post(
			"/v1/audit",
			files={
				"policy_doc": ("policy.pdf", _pdf_bytes()),
				"ui_asset": ("screen.png", _image_bytes(), "image/png"),
			},
		)
	assert response.status_code == 413
	assert response.json()["error"]["code"] == "upload_too_large"


def test_upstream_errors_are_sanitized_and_tempfiles_removed(monkeypatch) -> None:
	observed_paths = _mock_audit(
		monkeypatch,
		fail=ReportAPIError("secret-token C:\\Users\\private\\policy.pdf"),
	)
	with TestClient(main.app, raise_server_exceptions=False) as client:
		response = client.post(
			"/v1/audit",
			files={
				"policy_doc": ("policy.pdf", _pdf_bytes()),
				"ui_asset": ("screen.png", _image_bytes(), "image/png"),
			},
		)
	assert response.status_code == 502
	assert response.json()["error"]["audit_id"]
	assert "secret-token" not in response.text
	assert "C:\\Users" not in response.text
	assert all(not pdf.exists() and not image.exists() for pdf, image in observed_paths)


def test_audit_requests_use_distinct_tempdirs_and_ids(monkeypatch) -> None:
	observed_paths = _mock_audit(monkeypatch)
	with TestClient(main.app, raise_server_exceptions=False) as client:
		responses = [
			client.post(
				"/v1/audit",
				files={
					"policy_doc": ("policy.pdf", _pdf_bytes()),
					"ui_asset": ("screen.png", _image_bytes(), "image/png"),
				},
			)
			for _ in range(2)
		]
	assert all(response.status_code == 200 for response in responses)
	assert responses[0].json()["audit_id"] != responses[1].json()["audit_id"]
	assert observed_paths[0][0].parent != observed_paths[1][0].parent


def test_nullable_score_is_preserved_in_api_response(monkeypatch) -> None:
	_mock_audit(monkeypatch, score=None)
	with TestClient(main.app, raise_server_exceptions=False) as client:
		response = client.post(
			"/v1/audit",
			files={
				"policy_doc": ("policy.pdf", _pdf_bytes()),
				"ui_asset": ("screen.png", _image_bytes(), "image/png"),
			},
		)
	assert response.status_code == 200
	assert response.json()["compliance_score"] is None


def test_service_unavailable_timeout_and_internal_errors_are_sanitized(monkeypatch) -> None:
	timeout_error = ReportAPIError("private upstream detail")
	timeout_error.__cause__ = TimeoutError("private timeout detail")
	cases = [
		(ConfigurationError("missing secret"), 503, "service_unavailable"),
		(timeout_error, 504, "upstream_timeout"),
		(RuntimeError("private internal detail"), 500, "internal_error"),
	]
	for error, status, code in cases:
		_mock_audit(monkeypatch, fail=error)
		with TestClient(main.app, raise_server_exceptions=False) as client:
			response = client.post(
				"/v1/audit",
				files={
					"policy_doc": ("policy.pdf", _pdf_bytes()),
					"ui_asset": ("screen.png", _image_bytes(), "image/png"),
				},
			)
		assert response.status_code == status
		assert response.json()["error"]["code"] == code
		assert "private" not in response.text


def test_cors_allows_configured_local_origin_only() -> None:
	with TestClient(main.app, raise_server_exceptions=False) as client:
		allowed = client.get("/health", headers={"Origin": "http://localhost:5173"})
		blocked = client.get("/health", headers={"Origin": "https://untrusted.example"})
	assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
	assert "access-control-allow-origin" not in blocked.headers
