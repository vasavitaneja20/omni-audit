import {describe,it,expect} from 'vitest';
import {reportFile} from './reportExport';
import type {AuditAPIResponse} from '../types/audit';
const result:AuditAPIResponse={status:'completed',audit_id:'test-1',execution_time_seconds:2,framework_matches:[],compliance_score:null,summary:'No findings',statistics:{total_findings:0,non_compliant:0,compliant:0,insufficient_evidence:0,critical:0,high:0,medium:0,low:0},findings:[],recommendations:[],report_markdown:'# Report\nPolicy evidence',trace_id:null};
describe('report exports',()=>{
 it('preserves the entire response including null values',()=>{const f=reportFile(result,'json');expect(JSON.parse(f.content)).toEqual(result);expect(f.name).toBe('omniaudit-test-1.json');});
 it('preserves backend markdown verbatim',()=>{expect(reportFile(result,'md').content).toBe(result.report_markdown);});
 it('sanitizes filenames',()=>{expect(reportFile({...result,audit_id:'../bad/id'},'md').name).toBe('omniaudit-___bad_id.md');});
});
