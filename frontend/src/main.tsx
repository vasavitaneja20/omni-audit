import {AuditProvider} from './hooks/AuditContext';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import App from './App';
import './index.css';
const client = new QueryClient({defaultOptions:{mutations:{retry:false}}});
createRoot(document.getElementById('root')!).render(<StrictMode><QueryClientProvider client={client}><BrowserRouter><AuditProvider><App/></AuditProvider></BrowserRouter></QueryClientProvider></StrictMode>);
