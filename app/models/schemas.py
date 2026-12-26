"""Structured models shared by document retrieval and later audit stages."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RetrievedClause(BaseModel):
	"""A ranked policy chunk with its original source metadata."""

	model_config = ConfigDict(extra="forbid")

	rank: int = Field(ge=1)
	text: str = Field(min_length=1)
	source: str
	page: int = Field(ge=1)
	chunk_id: str
	similarity_score: float = Field(ge=-1.0, le=1.0)
	document_id: str | None = None
	total_pages: int | None = Field(default=None, ge=1)
	chunk_index: int | None = Field(default=None, ge=1)
	start_index: int | None = Field(default=None, ge=0)
	metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentStats(BaseModel):
	"""Diagnostic counts for a single ingested policy PDF."""

	total_pages: int = Field(ge=0)
	pages_with_text: int = Field(ge=0)
	chunks: int = Field(ge=0)
	indexed_vectors: int = Field(ge=0)
	embedding_dimensions: int | None = Field(default=None, ge=1)
	embedding_model: str
	document_id: str | None = None
	source: str | None = None


class Severity(str, Enum):
	"""Severity assigned to a visual finding."""

	critical = "critical"
	high = "high"
	medium = "medium"
	low = "low"


class ComplianceStatus(str, Enum):
	"""Evidence-backed outcome for a compliance finding."""

	compliant = "compliant"
	non_compliant = "non_compliant"
	insufficient_evidence = "insufficient_evidence"


class VisualFinding(BaseModel):
	"""Structured observation from a screenshot or video frame."""

	model_config = ConfigDict(extra="forbid")

	finding_id: str = Field(min_length=1)
	category: str = Field(min_length=1)
	title: str = Field(min_length=1)
	description: str = Field(min_length=1)
	severity: Severity
	visual_evidence: str = Field(min_length=1)
	location: str | None = None
	frame_timestamp: float | None = Field(default=None, ge=0)


class ComplianceFinding(BaseModel):
	"""A visual finding correlated with retrieved policy evidence."""

	model_config = ConfigDict(extra="forbid")

	visual_finding_id: str = Field(min_length=1)
	policy_evidence: list[RetrievedClause] = Field(default_factory=list)
	status: ComplianceStatus
	reasoning: str | None = None
	remediation: str | None = None


class AuditReport(BaseModel):
	"""Structured audit result; framework matches require explicit evidence."""

	model_config = ConfigDict(extra="forbid")

	summary: str
	framework_matches: list[str] = Field(default_factory=list)
	compliance_score: int | None = Field(default=None, ge=0, le=100)
	findings: list[ComplianceFinding] = Field(default_factory=list)
	recommendations: list[str] = Field(default_factory=list)
