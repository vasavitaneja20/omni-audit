from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.agents import (
	DOC_PARSER_QUERIES,
	AuditState,
	build_audit_graph,
	compliance_summarizer_agent,
	doc_parser_agent,
	run_compliance_audit,
)
from app.config import Settings
from app.models.schemas import (
	AuditReport,
	ComplianceFinding,
	ComplianceStatus,
	RetrievedClause,
	Severity,
	VisualFinding,
)
from app.services.document_service import PDFValidationError
from app.services.report_service import ComplianceReportService
from app.services.vision_service import VisualObservation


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


def _visual_finding(finding_id: str = "visual-1") -> VisualFinding:
	return VisualFinding(
		finding_id=finding_id,
		category="privacy",
		title="Visible personal value",
		description="An account value is visible.",
		severity=Severity.high,
		visual_evidence="The account field displays a value.",
	)


def test_summarizer_retrieves_per_finding_and_reuses_pipeline_index() -> None:
	first = _visual_finding("visual-1")
	second = _visual_finding("visual-2")
	clause = _clause("policy-p2-c1", 0.81)
	duplicate = _clause("policy-p2-c1", 0.96, page=3)
	pipeline = Mock()
	pipeline.config = Settings(rag_top_k=5)
	pipeline.retrieve.side_effect = [[clause, duplicate], [clause]]
	report_service = Mock()
	report_service.config = Settings(report_max_clauses_per_finding=2)
	report_service.generate_report.return_value = AuditReport(
		summary="Evidence attached.",
		compliance_score=None,
		findings=[],
	)
	report_service.render_markdown.return_value = "# report\n"
	state: AuditState = {
		"pdf_path": "policy.pdf",
		"ui_path": "screen.png",
		"visual_findings": [first, second],
	}

	update = compliance_summarizer_agent(
		state, pipeline=pipeline, report_service=report_service
	)

	assert pipeline.retrieve.call_count == 2
	pipeline.ingest_pdf.assert_not_called()
	assert pipeline.retrieve.call_args_list[0].kwargs["top_k"] == 2
	assert update["finding_evidence"][first.finding_id] == [duplicate]
	assert update["finding_evidence"][second.finding_id] == [clause]
	assert report_service.generate_report.call_count == 1
	assert "final_report" in update


def test_summarizer_empty_visual_findings_skip_retrieval_and_generation() -> None:
	pipeline = Mock()
	pipeline.config = Settings()
	report_service = ComplianceReportService()
	state: AuditState = {
		"pdf_path": "policy.pdf",
		"ui_path": "screen.png",
		"visual_findings": [],
	}

	update = compliance_summarizer_agent(
		state, pipeline=pipeline, report_service=report_service
	)

	pipeline.retrieve.assert_not_called()
	assert update["final_report"].compliance_score is None
	assert update["final_report"].findings == []
	assert "Scope Limitations" in update["report_markdown"]


def test_audit_graph_runs_all_nodes_and_runner_cleans_pipeline() -> None:
	visual = _visual_finding()
	clause = _clause("clause-1", 0.9)
	pipeline = Mock()
	pipeline.config = Settings()
	pipeline.get_extracted_text.return_value = "Policy text"
	pipeline.retrieve.return_value = [clause]
	vision_service = Mock()
	vision_service.analyze_asset.return_value = [
		VisualObservation(
			category="privacy",
			title=visual.title,
			description=visual.description,
			severity=visual.severity,
			visual_evidence=visual.visual_evidence,
		)
	]
	report_service = Mock()
	report_service.config = Settings()
	report_service.generate_report.return_value = AuditReport(
		summary="One observed issue.",
		compliance_score=85,
		findings=[],
	)
	report_service.render_markdown.return_value = "# final\n"
	factory = Mock(return_value=pipeline)

	result = run_compliance_audit(
		"policy.pdf",
		"screen.png",
		pipeline_factory=factory,
		vision_service=vision_service,
		report_service=report_service,
	)

	factory.assert_called_once_with()
	pipeline.ingest_pdf.assert_called_once_with("policy.pdf")
	vision_service.analyze_asset.assert_called_once_with("screen.png")
	assert result["final_report"].summary == "One observed issue."
	assert result["report_markdown"] == "# final\n"
	pipeline.clear.assert_called_once_with()


def test_audit_graph_failure_propagates_and_still_cleans_pipeline() -> None:
	pipeline = Mock()
	pipeline.ingest_pdf.side_effect = PDFValidationError("invalid policy")
	pipeline.config = Settings()
	with pytest.raises(PDFValidationError, match="invalid policy"):
		run_compliance_audit(
			"bad.pdf",
			"screen.png",
			pipeline_factory=lambda: pipeline,
			vision_service=Mock(),
			report_service=Mock(),
		)
	pipeline.clear.assert_called_once_with()


def test_each_audit_gets_a_fresh_pipeline_and_cleans_it() -> None:
        pipelines = [Mock(config=Settings()), Mock(config=Settings())]

        for pipeline in pipelines:
                pipeline.retrieve.return_value = []

        factory = Mock(side_effect=pipelines)
        vision_service = Mock()
        vision_service.analyze_asset.return_value = []
        report_service = ComplianceReportService(Settings())

        for _ in range(2):
                run_compliance_audit(
                        "policy.pdf",
                        "screen.png",
                        pipeline_factory=factory,
                        vision_service=vision_service,
                        report_service=report_service,
                )

        assert factory.call_count == 2
        assert pipelines[0] is not pipelines[1]

        for pipeline in pipelines:
                pipeline.ingest_pdf.assert_called_once_with("policy.pdf")
                pipeline.clear.assert_called_once_with()