
# OmniAudit — Multimodal AI Compliance Auditing Platform

OmniAudit is a cloud-deployed, full-stack AI platform that automates UI security, privacy and compliance assessments by combining multimodal visual analysis, Retrieval-Augmented Generation (RAG), and multi-agent orchestration.

The platform analyzes application screenshots and screen recordings against user-provided policy documents to identify potential compliance violations, retrieve supporting policy clauses, calculate compliance scores and generate actionable remediation reports.

## Live Deployment

| Service | URL |
|---|---|
| Web Application | [Launch OmniAudit](https://frontend-seven-fawn-27.vercel.app/) |
| Backend API | [FastAPI Backend](https://omniaudit-backend.onrender.com/) |
| API Documentation | [Swagger UI](https://omniaudit-backend.onrender.com/docs) |
| Health Check | [Service Health](https://omniaudit-backend.onrender.com/health) |

The backend is hosted on Render and the frontend is hosted on Vercel. Initial requests may experience cold-start delays.

## Key Features

- **Multimodal UI Analysis:** Processes screenshots and MP4 screen recordings using Google Gemini Vision.
- **Policy-Aware RAG:** Retrieves relevant policy clauses through semantic similarity search using Gemini embeddings and FAISS.
- **Multi-Agent Orchestration:** Coordinates document parsing, visual auditing and compliance assessment through LangGraph.
- **Evidence-Grounded Findings:** Associates compliance violations with retrieved policy clauses, source pages and visual observations.
- **Compliance Scoring:** Calculates deterministic, severity-weighted scores based on confirmed violations.
- **Interactive Analytics:** Presents severity distributions, compliance statistics, searchable findings and remediation recommendations.
- **Report Generation:** Supports structured JSON, Markdown and browser-based PDF exports.
- **AI Observability:** Integrates Langfuse for execution tracing, latency monitoring and available token usage metrics.
- **Cloud Deployment:** Hosts the React frontend and FastAPI backend as independently deployed services.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| UI and Visualization | Recharts, Lucide React, React Dropzone |
| Backend | Python 3.11+, FastAPI, Uvicorn, Pydantic |
| Agent Orchestration | LangGraph, LangChain |
| Generative AI | Google Gemini, Google GenAI SDK |
| Embeddings | Gemini Embedding |
| Vector Search | FAISS, NumPy |
| Document Processing | PyPDF, RecursiveCharacterTextSplitter |
| Visual Processing | OpenCV, Pillow |
| Observability | Langfuse |
| Testing | Pytest, Vitest |
| Deployment | Render, Vercel |
| Version Control | Git, GitHub |

## System Architecture

```mermaid
flowchart TD
    U[User] --> F[React TypeScript Frontend]
    F -->|HTTPS Multipart Request| B[FastAPI Backend]

    subgraph Vercel
        F
    end

    subgraph Render
        B --> H[File Validation and Temporary Storage]
        H --> G[LangGraph Audit Pipeline]
        G --> D[Document Parser Agent]
        D --> P[PDF Extraction and Chunking]
        P --> E[Gemini Embeddings]
        E --> R[FAISS Vector Index]

        D --> V[Visual UI Auditor Agent]
        V --> I[Image and Video Processing]
        I --> M[Gemini Vision]

        V --> C[Compliance Summarizer Agent]
        R -->|Relevant Policy Clauses| C
        C --> L[Gemini Report Generation]
        L --> S[Compliance Scoring and Report]
        S --> B
    end

    G -. Execution Tracing .-> T[Langfuse Cloud]
    B -->|Structured Audit Response| F
    F --> A[Analytics Dashboard and Reports]
```

## Multi-Agent Workflow

```mermaid
flowchart LR
    A([Start]) --> B[Document Parser]
    B --> C[Visual UI Auditor]
    C --> D[Finding Driven Retrieval]
    D --> E[Compliance Summarizer]
    E --> F[Scoring and Report Generation]
    F --> G([Completed Audit])
```

### 1. Document Parser Agent

- Extracts page-level policy text using PyPDF.
- Applies recursive character-based chunking.
- Generates semantic embeddings using Gemini.
- Constructs an isolated, in-memory FAISS index.
- Preserves source-page metadata and deterministic chunk identifiers.

### 2. Visual UI Auditor Agent

- Validates and processes PNG, JPEG and MP4 inputs.
- Resizes images and samples bounded video frames.
- Uses multimodal Gemini inference to identify visible security and privacy concerns.
- Produces structured observations with severity, visual evidence, location and timestamps where available.

### 3. Compliance Summarizer Agent

- Performs finding-driven retrieval against the indexed policy.
- Cross-references visual observations with relevant policy clauses.
- Classifies findings as compliant, non-compliant or insufficient evidence.
- Generates evidence-grounded reasoning and remediation recommendations.
- Produces structured audit reports and Markdown summaries.

## Retrieval-Augmented Generation

OmniAudit implements an asymmetric semantic retrieval pipeline using document and query embeddings.

| Parameter | Default Configuration |
|---|---|
| Embedding model | `gemini-embedding-001` |
| Chunk size | 1,000 characters |
| Chunk overlap | 200 characters |
| Top-K retrieval | 5 |
| Embedding batch size | 32 |
| Vector index | `faiss.IndexFlatIP` |
| Similarity metric | Cosine similarity through normalized vectors |

Each audit creates an independent vector index. Document embeddings are reused across retrieval queries within the same audit.

Retrieved policy clauses retain source information, page numbers, chunk identifiers and similarity scores for traceability.

Similarity scores represent semantic relevance rather than compliance confidence or probability.

## Multimodal Compliance Analysis

The visual auditing pipeline examines observable UI characteristics across several categories:

| Category | Example Findings |
|---|---|
| Authentication | Unmasked password fields |
| Data Privacy | Visible personally identifiable information |
| Payment Security | Unmasked sensitive payment information |
| Consent Management | Potentially inappropriate consent controls |
| Session Management | Observable session security indicators |
| Error Handling | Exposure of sensitive information in error messages |
| Accessibility | Missing or inadequate visible form labels |

Findings are assessed against the uploaded policy rather than automatically treated as violations of an external compliance framework.

## Compliance Scoring

OmniAudit applies deterministic severity-based penalties to confirmed non-compliant findings.

| Severity | Penalty |
|---|---:|
| Critical | 25 |
| High | 15 |
| Medium | 8 |
| Low | 3 |

```text
Compliance Score = max(0, 100 - Total Confirmed Violation Penalties)
```

Each unique confirmed violation contributes its applicable penalty. Findings classified as insufficient evidence do not automatically reduce the score.

When there is insufficient evidence to establish a meaningful score, the application returns an unassessed result.

The score is an illustrative assessment metric, not a formal compliance certification.

## Application Screenshots

### Home Page

![OmniAudit Home](docs/screenshots/home.png)

### Multimodal Audit Interface

![Audit Upload](docs/screenshots/upload.png)

### Compliance Analytics Dashboard

![Compliance Dashboard](docs/screenshots/dashboard.png)

### Evidence-Grounded Findings

![Audit Findings](docs/screenshots/findings.png)

### Report Generation

![Report Preview](docs/screenshots/report.png)

### Langfuse Observability

![Langfuse Trace](docs/screenshots/langfuse.png)

## Repository Structure

```text
omni-audit/
├── app/
│   ├── agents.py
│   ├── config.py
│   ├── main.py
│   ├── rag.py
│   ├── models/
│   │   ├── schemas.py
│   │   └── api_schemas.py
│   ├── services/
│   │   ├── document_service.py
│   │   ├── vision_service.py
│   │   ├── report_service.py
│   │   └── observability_service.py
│   └── utils/
│       └── file_handler.py
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── hooks/
│   │   ├── lib/
│   │   ├── pages/
│   │   ├── services/
│   │   └── types/
│   ├── package.json
│   └── vercel.json
├── sample_data/
│   ├── policies/
│   └── ui_assets/
├── scripts/
├── tests/
├── docs/
│   └── screenshots/
├── .env.example
├── requirements.txt
└── README.md
```

## Local Installation

### Prerequisites

- Python 3.11 or newer
- Node.js 22.12+ recommended
- Google Gemini API key
- Langfuse account and credentials (optional)

### Backend Setup

From the repository root in PowerShell:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

Copy-Item .env.example .env
```

Configure the required credentials in `.env`.

```env
GEMINI_API_KEY=your_api_key

GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_VISION_MODEL=gemini-2.5-flash
GEMINI_REPORT_MODEL=gemini-2.5-flash

LANGFUSE_ENABLED=false
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com

API_CORS_ORIGINS=http://localhost:5173
```

Start the backend:

```powershell
python -m uvicorn app.main:app --reload
```

Backend: http://localhost:8000

Swagger documentation: http://localhost:8000/docs

### Frontend Setup

Open a separate terminal:

```powershell
cd frontend
npm ci
Copy-Item .env.example .env
```

Configure the frontend environment variable:

```env
VITE_API_BASE_URL=http://localhost:8000
```

Start the development server:

```powershell
npm run dev
```

Frontend: http://localhost:5173

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Backend health check |
| GET | `/docs` | Interactive Swagger documentation |
| POST | `/v1/audit` | Execute a multimodal compliance audit |

### Audit Request

Content type: `multipart/form-data`

| Parameter | Type | Description |
|---|---|---|
| `policy_doc` | PDF | Compliance policy document |
| `ui_asset` | PNG, JPEG or MP4 | Screenshot or screen recording |

### Example Request

```powershell
curl.exe -X POST "http://localhost:8000/v1/audit" -F "policy_doc=@sample_data/policies/sample_security_policy.pdf" -F "ui_asset=@sample_data/ui_assets/insecure_login.png"
```

### Response Structure

The structured audit response includes:

- Audit identifier and execution time
- Compliance score
- Framework matches, where supported by policy evidence
- Compliance and severity statistics
- Visual findings and supporting policy clauses
- Reasoning and remediation recommendations
- Markdown report
- Langfuse trace identifier, when tracing is available

## Demo and Testing

Generate synthetic UI assets:

```powershell
python -m scripts.generate_ui_samples
```

Run the policy retrieval pipeline:

```powershell
python -m scripts.test_rag_pipeline
```

Run live semantic retrieval:

```powershell
python -m scripts.test_rag_pipeline --pdf sample_data/policies/sample_security_policy.pdf --live
```

Run live multimodal analysis:

```powershell
python -m scripts.test_vision_pipeline --asset insecure_login.png --live
```

Run an end-to-end audit:

```powershell
python -m scripts.test_audit_pipeline --asset insecure_login.png --live
```

Live commands require a valid Gemini API key and consume API quota.

### Automated Tests

The backend includes tests for document processing, semantic retrieval, visual analysis, agent orchestration, report generation, API handling and observability.

```powershell
python -m pytest -q --tb=short
```

Frontend tests:

```powershell
cd frontend
npm test
npm run build
```

Core workflows have undergone manual integration testing, including a deployed cloud audit. Some automated regression tests remain unresolved; the complete test suite is not claimed to pass.

## Cloud Deployment

### Backend — Render

- Native Python runtime
- GitHub-based deployment
- Environment-based credential configuration
- Configurable concurrency and upload limits
- Explicit CORS origin configuration
- Health-check endpoint

Start command:

```bash
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

### Frontend — Vercel

- Vite production build
- GitHub-based deployment
- Environment-configured backend URL
- SPA routing through `vercel.json`

The deployed architecture does not require local Docker or WSL.

## Security and Data Handling

- API credentials are configured through backend environment variables.
- Uploaded assets undergo file validation and temporary processing.
- Audit-specific vector indexes are isolated in memory.
- Temporary audit files are designed to be cleaned up after processing.
- Observability is designed to minimize sensitive payload exposure.
- CORS is restricted to explicitly configured frontend origins.

The current MVP does not implement authentication or per-user rate limiting. The public deployment is intended for demonstration rather than production use.

Uploaded policy text and visual assets may be processed by external AI services. Only synthetic or non-confidential documents should be used for public demonstrations.

## Current Limitations

- Scanned or image-only PDFs require OCR, which is not currently implemented.
- Video analysis is based on sampled frames rather than continuous inspection.
- AI-generated findings may contain false positives or miss violations.
- Visual evidence alone cannot establish backend security or complete regulatory compliance.
- Audit history is not persistently stored.
- Free-tier cloud hosting may introduce cold starts and resource limitations.
- Authentication, rate limiting and complete regression validation remain future work.

## Future Scope

- Authentication and role-based access control
- Persistent audit history and organization-level dashboards
- OCR-based policy ingestion
- Asynchronous audit processing
- Automated CI/CD regression validation
- Expanded compliance framework evaluation
- Visual bounding-box localization
- Comparative audits and compliance trend monitoring

## References

- [Google Gemini API](https://ai.google.dev/gemini-api/docs)
- [Google Gemini Embeddings](https://ai.google.dev/gemini-api/docs/embeddings)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [FAISS](https://github.com/facebookresearch/faiss)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Langfuse](https://langfuse.com/docs)
- [React](https://react.dev/)

## Author

**Vasavi Taneja**

B.Tech, Software Engineering  
Delhi Technological University

Developed as an independent full-stack AI engineering project exploring multimodal inference, agentic workflows, semantic retrieval and automated compliance assessment.
