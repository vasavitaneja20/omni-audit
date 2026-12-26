import json
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.models.schemas import (
	AuditReport,
	ComplianceStatus,
	RetrievedClause,
	Severity,
	VisualFinding,
)
from app.services.report_service import (
	ComplianceReportService,
	ReportValidationError,
)


def _finding(
	finding_id: str = "visual-1", severity: Severity = Severity.high
) -> VisualFinding:
	return VisualFinding(
		finding_id=finding_id,
		category="privacy",
		title="Visible personal value",
		description="An account value appears in a field.",
		severity=severity,
		visual_evidence="The account field displays a personal value.",
	)


def _clause(chunk_id: str = "clause-1", text: str = "Mask account values") -> RetrievedClause:
	return RetrievedClause(
		rank=1,
		text=text,
		source="policy.pdf",
		page=4,
		chunk_id=chunk_id,
		similarity_score=0.92,
	)


def _response(
	*,
	finding_ids: list[str] | None = None,
	chunk_ids: list[str] | None = None,
	status: str = "non_compliant",
	framework_matches: list[dict[str, object]] | None = None,
) -> str:
	ids = finding_ids if finding_ids is not None else ["visual-1"]
	chunks = chunk_ids if chunk_ids is not None else ["clause-1"]
	return json.dumps(
		{
			"summary": "The visible value conflicts with the supplied policy evidence.",
			"findings": [
				{
					"visual_finding_id": finding_id,
					"policy_chunk_ids": chunks,
					"status": status,
					"reasoning": "The clause requires masking the displayed value.",
					"remediation": "Mask the value by default.",
				}
				for finding_id in ids
			],
			"framework_matches": framework_matches or [],
			"recommendations": ["Review the affected field."],
		}
	)


class _FakeReportClient:
	def __init__(self, response_text: str) -> None:
		self.models = self
		self.response_text = response_text
		self.calls = []

	def generate_content(self, *, model, contents, config):
		self.calls.append((model, contents, config))
		return SimpleNamespace(text=self.response_text)


def test_structured_report_uses_validated_actual_clause_metadata_and_score() -> None:
	client = _FakeReportClient(_response())
	service = ComplianceReportService(Settings(gemini_api_key="test"), client=client)
	clause = _clause()

	report = service.generate_report(
		[_finding()], {"visual-1": [clause]}
	)

	assert report.findings[0].visual_finding_id == "visual-1"
	assert report.findings[0].policy_evidence == [clause]
	assert report.findings[0].policy_evidence[0].page == 4
	assert report.findings[0].status is ComplianceStatus.non_compliant
	assert report.compliance_score == 85
	assert client.calls[0][0] == "gemini-2.5-flash"
	assert client.calls[0][2].response_mime_type == "application/json"
	assert "response_json_schema" in client.calls[0][2].model_fields_set
	assert "response_schema" not in client.calls[0][2].model_fields_set


@pytest.mark.parametrize(
	"response_text, expected_error",
	[
		(_response(finding_ids=["unknown"]), "missing or unknown finding IDs"),
		(_response(finding_ids=[]), "missing or unknown finding IDs"),
		(_response(chunk_ids=["fabricated"]), "unsupported policy evidence"),
		(_response(chunk_ids=[], status="compliant"), "require retrieved policy evidence"),
		("not json", "malformed structured data"),
	],
)
def test_invalid_generated_references_are_rejected(
	response_text: str, expected_error: str
) -> None:
	service = ComplianceReportService(
		Settings(gemini_api_key="test"), client=_FakeReportClient(response_text)
	)

	with pytest.raises(ReportValidationError, match=expected_error):
		service.generate_report([_finding()], {"visual-1": [_clause()]})


def test_duplicate_generated_finding_ids_are_rejected() -> None:
	response_text = _response(finding_ids=["visual-1", "visual-1"])
	service = ComplianceReportService(
		Settings(gemini_api_key="test"), client=_FakeReportClient(response_text)
	)

	with pytest.raises(ReportValidationError, match="duplicate finding IDs"):
		service.generate_report([_finding()], {"visual-1": [_clause()]})


def test_framework_claim_requires_explicit_name_in_retrieved_text() -> None:
	response_text = _response(
		framework_matches=[{"name": "Fictional Standard", "policy_chunk_ids": ["clause-1"]}]
	)
	service = ComplianceReportService(
		Settings(gemini_api_key="test"), client=_FakeReportClient(response_text)
	)

	with pytest.raises(ReportValidationError, match="not explicitly named"):
		service.generate_report([_finding()], {"visual-1": [_clause()]})


def test_insufficient_evidence_and_empty_findings_keep_score_null_without_api() -> None:
	client = _FakeReportClient("unused")
	service = ComplianceReportService(Settings(), client=client)

	no_findings = service.generate_report([], {})
	no_policy = service.generate_report([_finding()], {"visual-1": []})

	assert no_findings.compliance_score is None
	assert no_findings.findings == []
	assert no_policy.compliance_score is None
	assert no_policy.findings[0].status is ComplianceStatus.insufficient_evidence
	assert client.calls == []


def test_scoring_is_deterministic_deduplicated_and_floored() -> None:
	findings = [_finding("critical", Severity.critical), _finding("high", Severity.high)]
	compliance = [
		SimpleNamespace(visual_finding_id="critical", status=ComplianceStatus.non_compliant),
		SimpleNamespace(visual_finding_id="critical", status=ComplianceStatus.non_compliant),
		SimpleNamespace(visual_finding_id="high", status=ComplianceStatus.non_compliant),
	]
	assert ComplianceReportService.calculate_score(findings, compliance) == 60
	assert ComplianceReportService.calculate_score(
		[_finding("critical", Severity.critical)] * 5,
		[SimpleNamespace(visual_finding_id="critical", status=ComplianceStatus.non_compliant)],
	) == 75
	assert ComplianceReportService.calculate_score(
		findings,
		[SimpleNamespace(visual_finding_id="critical", status=ComplianceStatus.insufficient_evidence)],
	) is None
	assert ComplianceReportService.calculate_score(
		[_finding(f"critical-{index}", Severity.critical) for index in range(5)],
		[
			SimpleNamespace(
				visual_finding_id=f"critical-{index}",
				status=ComplianceStatus.non_compliant,
			)
			for index in range(5)
		],
	) == 0


def test_markdown_has_scope_score_citations_and_remediation() -> None:
	report = AuditReport(
		summary="One evidence-backed finding.",
		framework_matches=[],
		compliance_score=85,
		findings=[
			{
				"visual_finding_id": "visual-1",
				"policy_evidence": [_clause()],
				"status": "non_compliant",
				"reasoning": "The visible value conflicts with policy.",
				"remediation": "Mask the value.",
			}
		],
		recommendations=["Review the field."],
	)

	markdown = ComplianceReportService.render_markdown(report)

	assert "Scope Limitations" in markdown
	assert "85/100" in markdown
	assert "policy.pdf, page 4, clause-1" in markdown
	assert "Remediation: Mask the value." in markdown