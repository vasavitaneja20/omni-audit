import {useState} from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import type {AuditAPIResponse} from '../../types/audit';
import {downloadReport} from '../../lib/reportExport';
import './reportExport.css';
export default function ReportExport({result}:{result:AuditAPIResponse}) {
 const [error,setError]=useState('');
 function save(format:'json'|'md') { try {downloadReport(result,format);setError('');} catch {setError('Download failed. Please try again.');} }
 return <section className="oa-report-export"><h3>Audit report</h3><p className="muted">Export the complete report, regardless of active findings filters.</p><div className="oa-export-actions"><button type="button" onClick={()=>save('json')}>Download JSON</button><button type="button" onClick={()=>save('md')}>Download Markdown</button><button type="button" onClick={()=>window.print()}>Print / Save as PDF</button></div>{error&&<p role="alert">{error}</p>}<article className="oa-print-report"><h1>OmniAudit — Compliance assessment</h1><p>Audit ID: {result.audit_id}</p><p>Compliance score: {result.compliance_score===null?'Not assessed':`${result.compliance_score}/100`}</p><p>Illustrative assessment, not a certification.</p><ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml components={{img:()=>null,a:({children})=><span>{children}</span>}}>{result.report_markdown || 'No Markdown report returned.'}</ReactMarkdown></article></section>;
}
