from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import errors
from langchain_core.documents import Document

from app.config import ConfigurationError, Settings
from app.models.schemas import RetrievedClause
from app.rag import (
	EmbeddingError,
	GeminiEmbeddingService,
	PolicyRAGPipeline,
	PolicyVectorStore,
	RAGError,
	RetrievalError,
	create_vector_store,
	retrieve_relevant_clauses,
	split_text_into_chunks,
)


def _document(text: str, page: int = 1, source: str = "policy.pdf") -> Document:
	return Document(
		page_content=text,
		metadata={"source": source, "page": page, "total_pages": 4},
	)


def test_splits_per_page_with_metadata_and_start_offsets() -> None:
	documents = [
		_document("A. " + "alpha " * 24, page=1),
		_document("B. " + "beta " * 24, page=2),
	]

	chunks = split_text_into_chunks(documents, chunk_size=40, chunk_overlap=8)

	assert len(chunks) > 2
	assert {chunk.metadata["page"] for chunk in chunks} == {1, 2}
	assert all(chunk.metadata["source"] == "policy.pdf" for chunk in chunks)
	assert all(chunk.metadata["document_id"] for chunk in chunks)
	assert all(chunk.metadata["chunk_id"] for chunk in chunks)
	assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(
		range(1, len(chunks) + 1)
	)
	assert all("start_index" in chunk.metadata for chunk in chunks)
	assert len({chunk.metadata["chunk_id"] for chunk in chunks}) == len(chunks)
	assert {chunk.metadata["page"] for chunk in chunks} == {1, 2}


def test_chunk_ids_are_distinct_for_different_documents() -> None:
	chunks = split_text_into_chunks(
		[_document("same text " * 8, source="first.pdf"), _document("same text " * 8, source="second.pdf")],
		chunk_size=30,
		chunk_overlap=5,
	)

	assert len({chunk.metadata["document_id"] for chunk in chunks}) == 2
	assert len({chunk.metadata["chunk_id"] for chunk in chunks}) == len(chunks)


def test_split_discards_whitespace_and_rejects_bad_overlap() -> None:
	assert split_text_into_chunks([_document(" \n  ")]) == []
	with pytest.raises(ValueError, match="chunk_overlap"):
		split_text_into_chunks([_document("content")], chunk_size=10, chunk_overlap=10)
	with pytest.raises(ValueError, match="chunk_size"):
		split_text_into_chunks([_document("content")], chunk_size=0, chunk_overlap=0)


class _FakeEmbeddingClient:
	def __init__(self, vector_function=None, failures=None):
		self.models = self
		self.vector_function = vector_function or (lambda text: [float(len(text)), 1.0])
		self.failures = list(failures or [])
		self.calls = []

	def embed_content(self, *, model, contents, config):
		self.calls.append((model, list(contents), config))
		if self.failures:
			failure = self.failures.pop(0)
			if failure is not None:
				raise failure
		return SimpleNamespace(
			embeddings=[
				SimpleNamespace(values=self.vector_function(content))
				for content in contents
			]
		)


def test_embedding_generation_batches_and_uses_retrieval_task_types() -> None:
	client = _FakeEmbeddingClient()
	service = GeminiEmbeddingService(
		Settings(gemini_api_key="test-key", rag_embedding_batch_size=2), client=client
	)
	documents = [_document(f"text {index}") for index in range(5)]

	vectors = service.generate_document_embeddings(documents)
	query_vector = service.generate_query_embedding("find policy")

	assert vectors.shape == (5, 2)
	assert vectors.dtype == np.float32
	assert query_vector.shape == (2,)
	assert [len(call[1]) for call in client.calls] == [2, 2, 1, 1]
	assert [call[2].task_type for call in client.calls] == [
		"RETRIEVAL_DOCUMENT",
		"RETRIEVAL_DOCUMENT",
		"RETRIEVAL_DOCUMENT",
		"RETRIEVAL_QUERY",
	]


@pytest.mark.parametrize(
	"values",
	[
		[[1.0, 0.0], [1.0]],
		[[float("nan"), 0.0]],
		[[0.0, 0.0]],
	],
)
def test_embedding_generation_rejects_invalid_vectors(values) -> None:
	class InvalidResponseClient(_FakeEmbeddingClient):
		def embed_content(self, *, model, contents, config):
			self.calls.append((model, list(contents), config))
			return SimpleNamespace(
				embeddings=[SimpleNamespace(values=vector) for vector in values]
			)

	client = InvalidResponseClient()
	service = GeminiEmbeddingService(Settings(gemini_api_key="test-key"), client=client)

	with pytest.raises(EmbeddingError):
		service.generate_document_embeddings(
			[_document(f"text {index}") for index in range(len(values))]
		)


def test_embedding_generation_requires_credentials_lazily() -> None:
	service = GeminiEmbeddingService(Settings())
	with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
		service.generate_document_embeddings([_document("policy text")])


def test_embedding_api_retries_transient_errors_only(monkeypatch) -> None:
	monkeypatch.setattr("app.rag.time.sleep", lambda _delay: None)
	transient = errors.ServerError(503, {"message": "temporary"})
	client = _FakeEmbeddingClient(failures=[transient, None])
	service = GeminiEmbeddingService(
		Settings(gemini_api_key="test-key", embedding_retry_limit=1), client=client
	)
	assert service.generate_query_embedding("query").shape == (2,)
	assert len(client.calls) == 2

	permanent_client = _FakeEmbeddingClient(
		failures=[errors.ClientError(403, {"message": "denied"}), None]
	)
	permanent_service = GeminiEmbeddingService(
		Settings(gemini_api_key="test-key", embedding_retry_limit=3),
		client=permanent_client,
	)
	with pytest.raises(EmbeddingError, match="HTTP 403"):
		permanent_service.generate_query_embedding("query")
	assert len(permanent_client.calls) == 1

	network_client = _FakeEmbeddingClient(failures=[ConnectionError("network"), None])
	network_service = GeminiEmbeddingService(
		Settings(gemini_api_key="test-key", embedding_retry_limit=1),
		client=network_client,
	)
	assert network_service.generate_query_embedding("query").shape == (2,)
	assert len(network_client.calls) == 2


class _SemanticEmbeddings:
	def __init__(self, fail_on_documents: bool = False) -> None:
		self.fail_on_documents = fail_on_documents
		self.document_calls = 0
		self.query_calls = 0

	@staticmethod
	def _vector(text: str) -> list[float]:
		text = text.lower()
		vector = [
			float("password" in text or "authentication" in text),
			float("privacy" in text or "personal" in text),
			float("payment" in text or "card" in text),
		]
		return vector if any(vector) else [0.1, 0.1, 0.1]

	def generate_document_embeddings(self, documents):
		self.document_calls += 1
		if self.fail_on_documents:
			raise EmbeddingError("test document embedding failure")
		return np.asarray([self._vector(document.page_content) for document in documents], dtype=np.float32)

	def generate_query_embedding(self, query):
		self.query_calls += 1
		return np.asarray(self._vector(query), dtype=np.float32)


def _indexed_store() -> PolicyVectorStore:
	documents = [
		Document(
			page_content=text,
			metadata={
				"source": "policy.pdf",
				"page": page,
				"total_pages": 3,
				"document_id": "doc-1",
				"chunk_id": f"doc-1_p{page}_c1",
				"chunk_index": page,
			},
		)
		for page, text in enumerate(
			["Password authentication must mask passwords.", "Protect personal privacy data.", "Mask payment card details."],
			start=1,
		)
	]
	store = create_vector_store()
	store.add_documents(
		documents,
		np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32),
	)
	return store


def test_faiss_normalizes_vectors_and_ranks_cosine_similarity() -> None:
	store = create_vector_store()
	documents = [_document("password clause", 1), _document("privacy clause", 2)]
	store.add_documents(documents, np.asarray([[10, 0], [1, 1]], dtype=np.float32))

	results = store.search(np.asarray([1, 0], dtype=np.float32), top_k=5)

	assert [result.page for result in results] == [1, 2]
	assert results[0].similarity_score == pytest.approx(1.0)
	assert results[1].similarity_score == pytest.approx(2**-0.5)
	assert all(isinstance(result, RetrievedClause) for result in results)


def test_store_rejects_dimension_mismatch_and_skips_duplicate_chunks() -> None:
	store = create_vector_store(embedding_dim=2)
	document = Document(page_content="policy", metadata={"chunk_id": "stable-id"})
	assert store.add_documents([document], np.asarray([[1, 0]], dtype=np.float32)) == 1
	assert store.add_documents([document], np.asarray([[1, 0]], dtype=np.float32)) == 0
	with pytest.raises(ValueError, match="dimension"):
		store.add_documents([_document("other")], np.asarray([[1, 0, 0]], dtype=np.float32))
	with pytest.raises(ValueError, match="dimension"):
		store.search(np.asarray([1, 0, 0], dtype=np.float32))


def test_retrieval_order_mapping_k_and_empty_store() -> None:
	provider = _SemanticEmbeddings()
	store = _indexed_store()
	results = retrieve_relevant_clauses("password authentication", store, k=10, service=provider)

	assert len(results) == 3
	assert results[0].page == 1
	assert results[0].text == "Password authentication must mask passwords."
	assert results[0].source == "policy.pdf"
	assert results[0].chunk_id == "doc-1_p1_c1"
	assert results[0].rank == 1
	assert retrieve_relevant_clauses(
		"password authentication", create_vector_store(), service=provider
	) == []

	empty_store = create_vector_store()
	assert empty_store.search(np.asarray([1, 0], dtype=np.float32)) == []
	assert empty_store.add_documents([], np.empty((0, 0), dtype=np.float32)) == 0


@pytest.mark.parametrize("query", ["", " \t ", None])
def test_invalid_queries_are_rejected(query) -> None:
	with pytest.raises(RetrievalError, match="query"):
		retrieve_relevant_clauses(query, create_vector_store(), service=_SemanticEmbeddings())


def test_pipeline_reuses_index_and_clears_state_after_failed_ingestion(
	tmp_path: Path, monkeypatch
) -> None:
	pdf_path = tmp_path / "policy.pdf"
	pdf_path.write_bytes(b"local test input")
	page_documents = [_document("Password authentication clause", page=1)]
	monkeypatch.setattr("app.rag.extract_pdf_text", lambda *_args: page_documents)
	provider = _SemanticEmbeddings()
	pipeline = PolicyRAGPipeline(
		Settings(rag_chunk_size=100, rag_chunk_overlap=10), embedding_service=provider
	)

	stats = pipeline.ingest_pdf(pdf_path)
	assert stats.total_pages == 4
	assert stats.pages_with_text == 1
	assert stats.indexed_vectors == 1
	assert pipeline.retrieve("password authentication")
	assert pipeline.retrieve("password masking")
	assert provider.document_calls == 1
	assert provider.query_calls == 2

	provider.fail_on_documents = True
	with pytest.raises(EmbeddingError):
		pipeline.ingest_pdf(pdf_path)
	assert pipeline.get_document_stats().indexed_vectors == 0
	with pytest.raises(RetrievalError, match="Ingest"):
		pipeline.retrieve("password authentication")


def test_pipeline_rejects_retrieval_before_ingestion_and_clear_releases_index() -> None:
	pipeline = PolicyRAGPipeline(embedding_service=_SemanticEmbeddings())
	with pytest.raises(RetrievalError, match="Ingest"):
		pipeline.retrieve("policy query")
	pipeline.clear()
	assert pipeline.get_document_stats().indexed_vectors == 0


def test_independent_pipeline_instances_do_not_share_documents(monkeypatch, tmp_path: Path) -> None:
	first_pdf = tmp_path / "first.pdf"
	second_pdf = tmp_path / "second.pdf"
	first_pdf.write_bytes(b"first")
	second_pdf.write_bytes(b"second")

	def extract(path, _config):
		return [_document(f"{Path(path).name} password clause", source=Path(path).name)]

	monkeypatch.setattr("app.rag.extract_pdf_text", extract)
	first_pipeline = PolicyRAGPipeline(embedding_service=_SemanticEmbeddings())
	second_pipeline = PolicyRAGPipeline(embedding_service=_SemanticEmbeddings())
	first_pipeline.ingest_pdf(first_pdf)
	second_pipeline.ingest_pdf(second_pdf)

	assert first_pipeline.retrieve("password")[0].source == "first.pdf"
	assert second_pipeline.retrieve("password")[0].source == "second.pdf"


def test_same_named_documents_in_different_paths_have_distinct_ids(
	monkeypatch, tmp_path: Path
) -> None:
	first_pdf = tmp_path / "first" / "policy.pdf"
	second_pdf = tmp_path / "second" / "policy.pdf"
	first_pdf.parent.mkdir()
	second_pdf.parent.mkdir()
	first_pdf.write_bytes(b"same content")
	second_pdf.write_bytes(b"same content")
	monkeypatch.setattr(
		"app.rag.extract_pdf_text",
		lambda path, _config: [_document("password policy", source=Path(path).name)],
	)
	first = PolicyRAGPipeline(embedding_service=_SemanticEmbeddings())
	second = PolicyRAGPipeline(embedding_service=_SemanticEmbeddings())

	first_id = first.ingest_pdf(first_pdf).document_id
	second_id = second.ingest_pdf(second_pdf).document_id

	assert first_id != second_id


def test_manual_evaluation_metrics_use_expected_page_ground_truth() -> None:
	from scripts.test_rag_pipeline import DEFAULT_QUERIES, calculate_retrieval_metrics

	results = {
		query: [
			RetrievedClause(
				rank=1,
				text="synthetic expected clause",
				source="sample_security_policy.pdf",
				page=page,
				chunk_id=f"sample-p{page}-c1",
				similarity_score=0.7,
			)
		]
		for query, page in zip(DEFAULT_QUERIES, [1, 2, 3, 4, 5, 7, 8], strict=True)
	}

	metrics = calculate_retrieval_metrics(results)
	assert metrics == {"hit_rate_at_1": 1.0, "hit_rate_at_3": 1.0, "mrr": 1.0}


def test_sample_pdf_runs_through_full_pipeline_offline() -> None:
	pdf_path = Path("sample_data/policies/sample_security_policy.pdf")
	pipeline = PolicyRAGPipeline(embedding_service=_SemanticEmbeddings())

	stats = pipeline.ingest_pdf(pdf_path)
	password_results = pipeline.retrieve("password authentication")
	payment_results = pipeline.retrieve("payment card")

	assert stats.total_pages == 8
	assert stats.pages_with_text == 8
	assert stats.chunks > stats.total_pages
	assert stats.indexed_vectors == stats.chunks
	assert password_results[0].page == 1
	assert payment_results[0].page == 4
