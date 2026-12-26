"""Public API response contracts, separate from internal audit state."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.schemas import ComplianceStatus, Severity


class AuditStatistics(BaseModel):
	model_config = ConfigDict(extra="forbid")

	total_findings: int = Field(ge=0)
	non_compliant: int = Field(ge=0)
	compliant: int = Field(ge=0)
	insufficient_evidence: int = Field(ge=0)
	critical: int = Field(ge=0)
	high: int = Field(ge=0)
	medium: int = Field(ge=0)
	low: int = Field(ge=0)


class APIEvidence(BaseModel):
	model_config = ConfigDict(extra="forbid")

	source: str
	page: int = Field(ge=1)
	chunk_id: str
	similarity_score: float = Field(ge=-1.0, le=1.0)
	text: str


class APIFinding(BaseModel):
	model_config = ConfigDict(extra="forbid")

	finding_id: str
	title: str
	category: str
	severity: Severity
	status: ComplianceStatus
	visual_evidence: str
	location: str | None = None
	timestamp: float | None = Field(default=None, ge=0)
	reasoning: str | None = None
	remediation: str | None = None
	policy_evidence: list[APIEvidence] = Field(default_factory=list)


class AuditAPIResponse(BaseModel):
	model_config = ConfigDict(extra="forbid")

	status: Literal["completed"] = "completed"
	audit_id: str
	execution_time_seconds: float = Field(ge=0)
	framework_matches: list[str]
	compliance_score: int | None = Field(default=None, ge=0, le=100)
	summary: str
	statistics: AuditStatistics
	findings: list[APIFinding]
	recommendations: list[str]
	report_markdown: str
	trace_id: str | None = None