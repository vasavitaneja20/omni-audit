"""LangGraph state and document parsing node for audit policies."""

from typing import Any, NotRequired, Sequence, TypedDict

from app.models.schemas import AuditReport, RetrievedClause, VisualFinding
from app.rag import PolicyRAGPipeline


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
