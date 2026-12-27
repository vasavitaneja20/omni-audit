export type Severity = 'critical' | 'high' | 'medium' | 'low';
export type ComplianceStatus = 'compliant' | 'non_compliant' | 'insufficient_evidence';
export interface AuditStatistics { total_findings:number; non_compliant:number; compliant:number; insufficient_evidence:number; critical:number; high:number; medium:number; low:number; }
export interface APIEvidence { source:string; page:number; chunk_id:string; similarity_score:number; text:string; }
export interface APIFinding { finding_id:string; title:string; category:string; severity:Severity; status:ComplianceStatus; visual_evidence:string; location:string|null; timestamp:number|null; reasoning:string|null; remediation:string|null; policy_evidence:APIEvidence[]; }
export interface AuditAPIResponse { status:'completed'; audit_id:string; execution_time_seconds:number; framework_matches:string[]; compliance_score:number|null; summary:string; statistics:AuditStatistics; findings:APIFinding[]; recommendations:string[]; report_markdown:string; trace_id:string|null; }
export interface APIError { error:{code:string;message:string;audit_id:string|null}; }
