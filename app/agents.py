"""LangGraph state and document parsing node for audit policies."""

from typing import Any, NotRequired, Sequence, TypedDict
import hashlib
import re

from app.models.schemas import AuditReport, RetrievedClause, VisualFinding
from app.rag import PolicyRAGPipeline
from app.services.vision_service import VisionService, VisualObservation


class AuditState(TypedDict):
	"""Serializable shared state passed between LangGraph audit nodes."""

	pdf_path: str
	ui_path: str
	pdf_text: NotRequired[str]
	rag_context: NotRequired[list[RetrievedClause]]
	visual_findings: NotRequired[list[VisualFinding]]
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
	pipeline.ingest_pdf(state["pdf_path"])
	pdf_text = pipeline.get_extracted_text()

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
	observations = vision_service.analyze_asset(state["ui_path"])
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
