# OmniAudit

OmniAudit is a Python 3.11+ compliance-auditing service. Phase 2 provides an
independently usable policy PDF retrieval engine. LangGraph orchestration,
visual analysis, audit endpoints, scoring, and report generation remain out of
scope until later phases.

## Setup

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add a valid `GEMINI_API_KEY` to `.env` for live embedding requests. Do not put
credentials in source control. The local `.env` is ignored by Git. Existing
Phase 1 app initialization does not require Gemini or Langfuse credentials.

## Phase 2 RAG architecture

`PolicyRAGPipeline` performs the following sequence for one policy at a time:

1. Validate file type/readability, size (25 MB default), and page count (500
  default), then extract each page with PyPDF.
2. Clean whitespace and control characters without paraphrasing; retain empty
  pages so following page numbers remain traceable.
3. Split each page independently with `RecursiveCharacterTextSplitter` using
  1,000-character chunks and 200-character overlap by default. Page/source
  metadata, deterministic document/chunk identifiers, and splitter start
  offsets are retained.
4. Generate embeddings in batches using Google's official `google-genai` SDK
  and `gemini-embedding-001`, with `RETRIEVAL_DOCUMENT` for chunks and
  `RETRIEVAL_QUERY` for queries.
5. Normalize vectors and add them to an in-memory `faiss.IndexFlatIP` index.
  For unit-length vectors, inner product equals cosine similarity, so this
  gives cosine ranking while FAISS performs efficient vector search. Scores
  are similarities, not probabilities or compliance confidence values.
6. Return typed `RetrievedClause` values in descending similarity order.

Each pipeline instance owns its index; separate documents/audits do not share
mutable global vector state. Repeated queries reuse the index and only embed
the new query. Failed ingestion clears the pipeline rather than exposing stale
or partial results.

The selected model is `gemini-embedding-001`: Google's current documentation
marks it stable and it supports the retrieval-specific task types needed for
asymmetric document/query search. `gemini-embedding-2` is newer but does not
accept `task_type`; it requires prompt prefixes instead. Model choice is
configurable with `GEMINI_EMBEDDING_MODEL`, but changing models requires
rebuilding the in-memory index so query and document vectors stay compatible.

References: [Google embeddings documentation](https://ai.google.dev/gemini-api/docs/embeddings)
and [Google GenAI Python SDK](https://github.com/googleapis/python-genai).

## Configuration

Copy `.env.example` to `.env`; credentials are never included in the example.

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_NAME` | `OmniAudit` | FastAPI title |
| `APP_ENV` | `development` | Environment label |
| `LOG_LEVEL` | `INFO` | Log verbosity |
| `GEMINI_API_KEY` | unset | Required only when embedding is first requested |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Google embedding model |
| `RAG_CHUNK_SIZE` | `1000` | Maximum chunk characters |
| `RAG_CHUNK_OVERLAP` | `200` | Chunk overlap characters; must be below chunk size |
| `RAG_TOP_K` | `5` | Default result count |
| `RAG_EMBEDDING_BATCH_SIZE` | `32` | Texts per SDK embedding request |
| `RAG_MIN_SIMILARITY` | unset | Optional cosine-similarity floor in `[-1, 1]` |
| `PDF_MAX_SIZE_MB` | `25` | Maximum accepted PDF file size |
| `PDF_MAX_PAGES` | `500` | Maximum accepted PDF page count |
| `EMBEDDING_REQUEST_TIMEOUT_SECONDS` | `30` | Per-request timeout |
| `EMBEDDING_RETRY_LIMIT` | `3` | Retries after the initial request for transient failures |
| `LANGFUSE_PUBLIC_KEY` | unset | Reserved for later tracing integration |
| `LANGFUSE_SECRET_KEY` | unset | Reserved for later tracing integration |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Reserved Langfuse endpoint |

Only transient transport failures and API 429/5xx errors are retried, with
exponential delays capped at four seconds. Authentication/configuration errors
are not retried. The Gemini SDK client is created lazily, so imports and offline
tests do not need credentials or make network requests.

## PDF extraction

`extract_pdf_text()` returns one LangChain `Document` per source page with
`source`, one-based `page`, and `total_pages` metadata. Blank pages are retained
as empty documents; a fully textless PDF raises an OCR-related explanation.
Scanned/image-only PDFs are not supported in this phase; OCR is not implemented.
Encrypted, unreadable, oversized, and over-limit PDFs fail with explicit
document-processing errors.

## Manual pipeline test

The bundled fictional policy lives at
`sample_data/policies/sample_security_policy.pdf`. Offline mode extracts and
chunks without making an API request or displaying fabricated search results:

```powershell
python -m scripts.test_rag_pipeline
python -m scripts.test_rag_pipeline --pdf sample_data/policies/sample_security_policy.pdf
```

To build the FAISS index using real Gemini vectors and run the seven default
queries, explicitly pass `--live`:

```powershell
python -m scripts.test_rag_pipeline --pdf sample_data/policies/sample_security_policy.pdf --live
```

Run one custom query against the real index:

```powershell
python -m scripts.test_rag_pipeline --pdf sample_data/policies/sample_security_policy.pdf --query "How should sensitive payment information be displayed?" --live
```

Live mode reports actual Hit Rate@1, Hit Rate@3, and Mean Reciprocal Rank
(MRR) for the default queries, using their known policy pages as relevance
labels. It reports no quality metrics in offline mode. The supplied expected
pages are: password masking 1, personal information 2, consent 3, payment
masking 4, inactivity/logout 5, error disclosure 7, and accessibility 8.

## Tests

Offline tests use deterministic mocked embedding responses and real FAISS
operations; they do not call Google or consume API credits.

```powershell
python -m pytest -q
```

## Limitations

- Scanned PDFs require OCR and are rejected when no text can be extracted.
- The vector index is in memory only and is discarded when the pipeline is
  cleared or the process exits.
- The sample policy is synthetic test material, not an official standard.
- Semantic retrieval quality must be measured with live Google embeddings;
  mocked tests establish code behavior, not real-world ranking quality.
- This phase does not implement audit orchestration, visual analysis, scoring,
  report generation, FastAPI audit routes, Langfuse, persistence, or deployment.