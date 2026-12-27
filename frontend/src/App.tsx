import { Routes, Route, Navigate } from 'react-router-dom';
import Layout from './components/layout/Layout';
import Home from './pages/Home';
import NewAudit from './pages/NewAudit';
import AuditResults from './pages/AuditResults';
export default function App(){return <Routes><Route element={<Layout/>}><Route index element={<Home/>}/><Route path="audit/new" element={<NewAudit/>}/><Route path="audit/results" element={<AuditResults/>}/><Route path="*" element={<Navigate to="/" replace/>}/></Route></Routes>}
