"""LangGraph state and document parsing node for audit policies."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, NotRequired, TypedDict, cast
import hashlib

from app.config import Settings, settings
from app.models.schemas import AuditReport, RetrievedClause, VisualFinding
from app.rag import PolicyRAGPipeline
from app.services.observability_service import observability
from app.services.report_service import ComplianceReportService, ReportValidationError
from app.services.vision_service import VisionService, VisualObservation


class AuditState(TypedDict):
	"""Serializable shared state passed between LangGraph audit nodes."""

	pdf_path: str
	ui_path: str
	pdf_text: NotRequired[str]
	rag_context: NotRequired[list[RetrievedClause]]
	visual_findings: NotRequired[list[VisualFinding]]
	finding_evidence: NotRequired[dict[str, list[RetrievedClause]]]
	final_report: NotRequired[AuditReport]
	report_markdown: NotRequired[str]
	errors: NotRequired[list[str]]


DOC_PARSER_QUERIES: tuple[str, ...] = (
	"Authentication requirements for passwords, login, and account access",
	"Privacy notices, personal information collection, and user consent",
	"Access control requirements and restrictions for user permissions",
	"Protection and masking of sensitive personal and payment information",
	"Accessibility requirements for labeled forms and input fields",
)


def doc_parser_agent(
	state: AuditState,
	*,
	pipeline: PolicyRAGPipeline,
	queries: Sequence[str] = DOC_PARSER_QUERIES,
) -> dict[str, Any]:
	"""Ingest the audit policy and return extracted text plus deduplicated clauses."""
	with observability.span(
		"document_ingestion",
		metadata={"operation": "document_ingestion"},
	) as ingestion_span:
		stats = pipeline.ingest_pdf(state["pdf_path"])
		pdf_text = pipeline.get_extracted_text()
		ingestion_span.update_metadata(
			page_count=stats.total_pages,
			chunk_count=stats.chunks,
			status="completed",
		)

	clauses_by_id: dict[str, RetrievedClause] = {}
	for query in queries:
		for clause in pipeline.retrieve(query):
			current = clauses_by_id.get(clause.chunk_id)
			if current is None or clause.similarity_score > current.similarity_score:
				clauses_by_id[clause.chunk_id] = clause

	ordered_clauses = sorted(
		clauses_by_id.values(),
		key=lambda clause: clause.similarity_score,
		reverse=True,
	)
	rag_context = [
		clause.model_copy(update={"rank": rank})
		for rank, clause in enumerate(ordered_clauses, start=1)
	]
	return {"pdf_text": pdf_text, "rag_context": rag_context}


def _finding_identity(finding: VisualObservation) -> tuple[str, str, str]:
	category = " ".join(finding.category.casefold().split())
	title = " ".join(finding.title.casefold().split())
	location = " ".join((finding.location or "").casefold().split())
	return category, title, location


def _finding_id(asset_path: str, finding: VisualObservation) -> str:
	category, title, location = _finding_identity(finding)
	identity = f"{asset_path}\0{category}\0{title}\0{location}"
	return f"visual-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:20]}"


def visual_auditor_agent(
	state: AuditState,
	*,
	vision_service: VisionService,
) -> dict[str, list[VisualFinding]]:
	"""Analyze the supplied UI asset and return stable, deduplicated findings."""
	file_type = state["ui_path"].rsplit(".", 1)[-1].casefold() if "." in state["ui_path"] else "unknown"
	with observability.span(
		"visual_analysis",
		metadata={"operation": "visual_analysis", "file_type": file_type},
	) as visual_span:
		observations = vision_service.analyze_asset(state["ui_path"])
		visual_span.update_metadata(finding_count=len(observations))
	unique: dict[tuple[str, str, str], list[VisualObservation]] = {}
	for observation in observations:
		unique.setdefault(_finding_identity(observation), []).append(observation)

	visual_findings: list[VisualFinding] = []
	for grouped_observations in unique.values():
		first = grouped_observations[0]
		timestamps = sorted(
			{
				observation.frame_timestamp
				for observation in grouped_observations
				if observation.frame_timestamp is not None
			}
		)
		evidence_parts: list[str] = []
		for observation in grouped_observations:
			if observation.visual_evidence not in evidence_parts:
				evidence_parts.append(observation.visual_evidence)
		evidence = "; ".join(evidence_parts)
		if timestamps:
			timestamp_text = ", ".join(f"{timestamp:.3f}s" for timestamp in timestamps)
			evidence = f"Observed at {timestamp_text}. {evidence}"
		visual_findings.append(
			VisualFinding(
				finding_id=_finding_id(state["ui_path"], first),
				category=first.category,
				title=first.title,
				description=first.description,
				severity=first.severity,
				visual_evidence=evidence,
				location=first.location,
				frame_timestamp=timestamps[0] if timestamps else None,
			)
		)
	return {"visual_findings": visual_findings}


def compliance_summarizer_agent(
	state: AuditState,
	*,
	pipeline: PolicyRAGPipeline,
	report_service: ComplianceReportService,
) -> dict[str, Any]:
	"""Retrieve policy evidence per visual finding and build its validated report."""
	visual_findings = state.get("visual_findings", [])
	if not visual_findings:
		report = report_service.empty_report()
		return {
			"finding_evidence": {},
			"final_report": report,
			"report_markdown": report_service.render_markdown(report),
		}
	if len(visual_findings) > report_service.config.report_max_visual_findings:
		raise ReportValidationError("Visual finding count exceeds the configured report limit")

	unique_findings: dict[str, VisualFinding] = {}
	for finding in visual_findings:
		prior = unique_findings.get(finding.finding_id)
		if prior is not None and prior != finding:
			raise ReportValidationError("Duplicate visual finding ID has conflicting content")
		unique_findings.setdefault(finding.finding_id, finding)

	config = report_service.config
	top_k = min(
		pipeline.config.rag_top_k,
		config.report_max_clauses_per_finding,
	)
	evidence_by_finding: dict[str, list[RetrievedClause]] = {}
	for finding in unique_findings.values():
		query = "\n".join((finding.category, finding.title, finding.description))[:1500]
		clauses_by_id: dict[str, RetrievedClause] = {}
		with observability.span(
			"targeted_evidence_retrieval",
			metadata={"operation": "targeted_evidence_retrieval", "top_k": top_k},
		) as evidence_span:
			retrieved_clauses = pipeline.retrieve(query, top_k=top_k)
			evidence_span.update_metadata(result_count=len(retrieved_clauses))
			for clause in retrieved_clauses:
				prior = clauses_by_id.get(clause.chunk_id)
				if prior is None or clause.similarity_score > prior.similarity_score:
					clauses_by_id[clause.chunk_id] = clause
		evidence_by_finding[finding.finding_id] = sorted(
			clauses_by_id.values(),
			key=lambda clause: clause.similarity_score,
			reverse=True,
		)[:top_k]

	with observability.span(
		"compliance_report_generation",
		metadata={
			"operation": "compliance_report_generation",
			"finding_count": len(unique_findings),
		},
	):
		report = report_service.generate_report(
			list(unique_findings.values()), evidence_by_finding
		)
	return {
		"finding_evidence": evidence_by_finding,
		"final_report": report,
		"report_markdown": report_service.render_markdown(report),
	}


def build_audit_graph(
	*,
	pipeline: PolicyRAGPipeline,
	vision_service: VisionService,
	report_service: ComplianceReportService,
) -> Any:
	"""Build the sequential audit graph around dependencies for one audit."""
	from langgraph.graph import END, START, StateGraph

	graph = StateGraph(AuditState)
	graph.add_node(
		"doc_parser_agent",
		lambda state: doc_parser_agent(state, pipeline=pipeline),
	)
	graph.add_node(
		"visual_auditor_agent",
		lambda state: visual_auditor_agent(state, vision_service=vision_service),
	)
	graph.add_node(
		"compliance_summarizer_agent",
		lambda state: compliance_summarizer_agent(
			state,
			pipeline=pipeline,
			report_service=report_service,
		),
	)
	graph.add_edge(START, "doc_parser_agent")
	graph.add_edge("doc_parser_agent", "visual_auditor_agent")
	graph.add_edge("visual_auditor_agent", "compliance_summarizer_agent")
	graph.add_edge("compliance_summarizer_agent", END)
	return graph.compile()


def run_compliance_audit(
	pdf_path: str,
	ui_path: str,
	*,
	pipeline_factory: Callable[[], PolicyRAGPipeline] | None = None,
	vision_service: VisionService | None = None,
	report_service: ComplianceReportService | None = None,
	config: Settings = settings,
) -> AuditState:
	"""Run one isolated synchronous audit and release its policy index afterward."""
	pipeline = pipeline_factory() if pipeline_factory else PolicyRAGPipeline(config=config)
	bound_vision_service = vision_service or VisionService(config=config)
	bound_report_service = report_service or ComplianceReportService(config=config)
	try:
		graph = build_audit_graph(
			pipeline=pipeline,
			vision_service=bound_vision_service,
			report_service=bound_report_service,
		)
		result = graph.invoke({"pdf_path": pdf_path, "ui_path": ui_path})
		return cast(AuditState, result)
	finally:
		pipeline.clear()
