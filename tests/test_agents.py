from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.agents import DOC_PARSER_QUERIES, AuditState, doc_parser_agent
from app.models.schemas import (
	AuditReport,
	ComplianceFinding,
	ComplianceStatus,
	RetrievedClause,
	Severity,
	VisualFinding,
)
from app.services.document_service import PDFValidationError


def _clause(chunk_id: str, score: float, page: int = 2) -> RetrievedClause:
	return RetrievedClause(
		rank=1,
		text=f"Policy evidence for {chunk_id}",
		source="policy.pdf",
		page=page,
		chunk_id=chunk_id,
		similarity_score=score,
	)


def test_audit_schemas_validate_and_serialize_structured_json() -> None:
	visual_finding = VisualFinding(
		finding_id="visual-1",
		category="privacy",
		title="Unmasked account value",
		description="The account value is visible in the form.",
		severity=Severity.high,
		visual_evidence="The full value appears in the account field.",
		location="Account form",
		frame_timestamp=2.5,
	)
	compliance_finding = ComplianceFinding(
		visual_finding_id=visual_finding.finding_id,
		policy_evidence=[_clause("policy-p2-c1", 0.91)],
		status=ComplianceStatus.non_compliant,
		remediation="Mask the value by default.",
	)
	report = AuditReport(
		summary="One evidence-backed finding.",
		framework_matches=[],
		compliance_score=None,
		findings=[compliance_finding],
		recommendations=["Mask sensitive values."],
	)

	serialized = report.model_dump_json()
	assert '"status":"non_compliant"' in serialized
	assert '"severity":"high"' in visual_finding.model_dump_json()
	assert report.compliance_score is None

	with pytest.raises(ValidationError):
		VisualFinding(
			finding_id="visual-2",
			category="privacy",
			title="Invalid severity",
			description="Invalid value.",
			severity="urgent",
			visual_evidence="Evidence",
		)
	with pytest.raises(ValidationError):
		ComplianceFinding(
			visual_finding_id="visual-1",
			status="unknown",
		)


def test_audit_state_requires_input_paths_and_allows_partial_fields() -> None:
	state: AuditState = {"pdf_path": "policy.pdf", "ui_path": "screen.png"}
	assert state["pdf_path"] == "policy.pdf"


def test_doc_parser_ingests_once_and_deduplicates_by_best_score() -> None:
	first = _clause("chunk-a", 0.72)
	better_duplicate = _clause("chunk-a", 0.94, page=3)
	other = _clause("chunk-b", 0.81, page=4)
	pipeline = Mock()
	pipeline.get_extracted_text.return_value = "Extracted policy text."
	pipeline.retrieve.side_effect = [
		[first, other],
		[better_duplicate],
		[],
		[],
		[],
	]
	state: AuditState = {"pdf_path": "policy.pdf", "ui_path": "screen.png"}

	update = doc_parser_agent(state, pipeline=pipeline)

	pipeline.ingest_pdf.assert_called_once_with("policy.pdf")
	pipeline.get_extracted_text.assert_called_once_with()
	assert pipeline.retrieve.call_count == len(DOC_PARSER_QUERIES)
	assert state == {"pdf_path": "policy.pdf", "ui_path": "screen.png"}
	assert update["pdf_text"] == "Extracted policy text."
	assert [clause.chunk_id for clause in update["rag_context"]] == [
		"chunk-a",
		"chunk-b",
	]
	assert update["rag_context"][0].similarity_score == 0.94
	assert update["rag_context"][0].page == 3
	assert [clause.rank for clause in update["rag_context"]] == [1, 2]


def test_doc_parser_propagates_ingestion_failure_without_retrieving() -> None:
	pipeline = Mock()
	pipeline.ingest_pdf.side_effect = PDFValidationError("invalid policy PDF")
	state: AuditState = {"pdf_path": "broken.pdf", "ui_path": "screen.png"}

	with pytest.raises(PDFValidationError, match="invalid policy PDF"):
		doc_parser_agent(state, pipeline=pipeline)

	pipeline.retrieve.assert_not_called()
	pipeline.get_extracted_text.assert_not_called()
