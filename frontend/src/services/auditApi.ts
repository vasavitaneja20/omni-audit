import axios from 'axios';
import type {AuditAPIResponse} from '../types/audit';
export const auditApi=axios.create({baseURL:import.meta.env.VITE_API_BASE_URL||'http://localhost:8000',timeout:600000});
export async function submitAudit(policy:File,asset:File){const data=new FormData();data.append('policy_doc',policy);data.append('ui_asset',asset);const response=await auditApi.post<AuditAPIResponse>('/v1/audit',data);return response.data;}
export function auditError(error:unknown):string{if(axios.isAxiosError(error)){if(error.code==='ECONNABORTED'||error.code==='ETIMEDOUT')return 'The request timed out. The server may still be processing it.';if(!error.response)return 'Cannot reach the audit service. Check FastAPI and CORS configuration.';const body=error.response.data;const message=body?.error?.message??body?.message;return typeof message==='string'?message:`Audit request failed (HTTP ${error.response.status}).`;}return 'Unable to complete the audit.';}
