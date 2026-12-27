import {createContext,useContext,useState,type ReactNode} from 'react';
import type {AuditAPIResponse} from '../types/audit';
const Context=createContext<{result:AuditAPIResponse|null;setResult:(r:AuditAPIResponse|null)=>void}|null>(null);
export function AuditProvider({children}:{children:ReactNode}){const [result,setResult]=useState<AuditAPIResponse|null>(null);return <Context.Provider value={{result,setResult}}>{children}</Context.Provider>}
export function useAudit(){const c=useContext(Context);if(!c)throw new Error('Missing AuditProvider');return c;}
