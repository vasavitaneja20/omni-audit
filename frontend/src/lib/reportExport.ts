import type { AuditAPIResponse } from '../types/audit';
export function reportFile(result: AuditAPIResponse, format: 'json' | 'md') {
  const id = result.audit_id.replace(/[^a-zA-Z0-9_-]/g, '_') || 'audit';
  return { name: `omniaudit-${id}.${format}`, mime: format === 'json' ? 'application/json' : 'text/markdown;charset=utf-8', content: format === 'json' ? JSON.stringify(result, null, 2) : result.report_markdown };
}
export function downloadReport(result: AuditAPIResponse, format: 'json' | 'md') {
  const file = reportFile(result, format);
  const url = URL.createObjectURL(new Blob([file.content], { type: file.mime }));
  const link = document.createElement('a');
  link.href = url; link.download = file.name;
  document.body.appendChild(link); link.click(); link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
