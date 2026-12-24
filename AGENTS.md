# AGENTS.md — OmniAudit Development Guidelines

## Project Objective
Build OmniAudit, an AI-powered compliance auditing system using RAG, multimodal AI and LangGraph.

## Architecture
- FastAPI: REST API
- LangChain: PDF processing, splitting and model integration
- LangGraph: Agent orchestration
- Google Gemini: LLM and vision capabilities
- Google GenAI: Embeddings
- FAISS: Local vector retrieval
- Langfuse: Observability
- Docker: Containerization
- Google Cloud Run: Deployment

## Coding Guidelines
- Use Python 3.11+.
- Follow modular architecture.
- Use type hints.
- Use Pydantic for validation.
- Keep business logic outside API route handlers.
- Avoid unnecessary abstractions.
- Use descriptive variable and function names.
- Handle errors explicitly.
- Do not suppress exceptions silently.
- Do not leave unfinished TODOs or placeholder implementations in completed modules.

## Security
- Never hardcode credentials.
- Load secrets from environment variables.
- Validate uploaded file types and sizes.
- Generate safe temporary filenames.
- Prevent path traversal.
- Clean up temporary files.
- Avoid logging API keys or sensitive uploaded content.

## AI Implementation
- Use structured JSON outputs wherever possible.
- Validate LLM outputs before using them.
- Preserve policy source and page metadata.
- Never invent policy clauses.
- Distinguish visual observations from inferred security risks.
- Do not claim framework compliance without supporting evidence.
- Keep the compliance score calculation deterministic and documented.
- Handle model failures and malformed responses.

## Testing
- Write unit tests for each module.
- Test API endpoints.
- Test invalid uploads.
- Test missing environment variables.
- Test malformed model responses.
- Test the complete audit workflow.
- Do not consider a feature complete until its tests pass.

## Development Workflow
- Work on one milestone at a time.
- Inspect existing code before modifying it.
- Avoid rewriting working modules unnecessarily.
- Do not change public interfaces without explaining why.
- Run relevant tests after each implementation.
- Report files created or modified, commands executed, test results and outstanding issues.

## Completion Criteria
A task is complete only when:
1. Its implementation exists.
2. Its dependencies are documented.
3. Its error handling is implemented.
4. Its tests pass.
5. It integrates correctly with the existing architecture.

## Execution and Token Efficiency Rules

- Implement only explicitly requested functionality.
- Inspect only directly relevant files and dependencies.
- Avoid repeated file reads and unnecessary exploration.
- No upfront implementation plan unless requested.
- No unsolicited refactoring or additional features.
- Preserve existing architecture and working code.
- Make minimal, focused edits.
- Do not install or upgrade dependencies unless essential.
- Do not modify .env or expose credentials.
- Do not make live API calls.
- Write requested tests but leave execution to the user
  unless explicitly instructed otherwise.
- Do not generate sample files unless requested.
- Do not update documentation unless requested.
- No automatic debugging loops.
- Never weaken validation or tests to resolve errors.
- Stop once the requested implementation is complete.
- Final response: modified files, required commands,
  assumptions and blockers only. Maximum 100 words.