"""Policy PDF chunking, embeddings, in-memory FAISS search, and RAG pipeline."""

from collections import defaultdict
import hashlib
import logging
from pathlib import Path
import time
from typing import Any, Protocol, Sequence

import faiss
import httpx
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import ConfigurationError, Settings, settings
from app.models.schemas import DocumentStats, RetrievedClause
from app.services.observability_service import observability
from app.services.document_service import extract_pdf_text


logger = logging.getLogger(__name__)


class RAGError(RuntimeError):
	"""Base exception for retrieval pipeline failures."""


class EmbeddingError(RAGError):
	"""Raised when Google embedding generation fails or returns invalid data."""


class RetrievalError(RAGError):
	"""Raised when a retrieval request cannot be executed."""


class EmbeddingProvider(Protocol):
	def generate_document_embeddings(self, documents: Sequence[Document]) -> np.ndarray:
		...

	def generate_query_embedding(self, query: str) -> np.ndarray:
		...


def _validate_embedding_matrix(values: Any, expected_count: int) -> np.ndarray:
	try:
		matrix = np.asarray(values, dtype=np.float32)
	except (TypeError, ValueError) as error:
		raise EmbeddingError("Embedding response contains invalid vector values") from error
	if matrix.ndim != 2 or matrix.shape[0] != expected_count or matrix.shape[1] == 0:
		raise EmbeddingError("Embedding response has an invalid vector count or shape")
	if not np.isfinite(matrix).all():
		raise EmbeddingError("Embedding response contains non-finite vector values")
	if np.any(np.linalg.norm(matrix, axis=1) == 0):
		raise EmbeddingError("Embedding response contains a zero-length vector")
	return np.ascontiguousarray(matrix, dtype=np.float32)


class GeminiEmbeddingService:
	"""Lazily initialized Google GenAI embedding client with bounded retries."""

	def __init__(
		self,
		config: Settings = settings,
		client: Any | None = None,
	) -> None:
		self.config = config
		self._client = client

	def _get_client(self) -> Any:
		if self._client is not None:
			return self._client
		api_key = self.config.require_gemini_api_key()
		try:
			from google import genai
			from google.genai import types

			self._client = genai.Client(
				api_key=api_key,
				http_options=types.HttpOptions(
					timeout=round(self.config.embedding_request_timeout_seconds * 1000)
				),
			)
		except ConfigurationError:
			raise
		except (ImportError, ValueError) as error:
			raise EmbeddingError("Could not initialize the Google GenAI client") from error
		return self._client

	@staticmethod
	def _is_transient_transport_error(error: Exception) -> bool:
		if isinstance(
			error,
			(
				httpx.TimeoutException,
				httpx.NetworkError,
			TimeoutError,
			ConnectionError,
			),
		):
			return True
		return any(
			base.__name__
			in {
				"Timeout",
				"TimeoutException",
				"NetworkError",
				"ConnectError",
				"ReadError",
				"ConnectionError",
			}
			for base in type(error).__mro__
		)

	def _embed_batch(self, texts: list[str], task_type: str) -> np.ndarray:
		if not texts or any(not text.strip() for text in texts):
			raise EmbeddingError("Embedding input must contain non-empty text")
		client = self._get_client()
		try:
			from google.genai import errors, types
		except ImportError as error:
			raise EmbeddingError("The google-genai package is required for embeddings") from error
		request_config = types.EmbedContentConfig(task_type=task_type)
		attempts = self.config.embedding_retry_limit + 1
		for attempt in range(attempts):
			try:
				with observability.generation(
					"embedding_request",
					model=self.config.gemini_embedding_model,
					operation=task_type.casefold(),
					retry_count=attempt,
					metadata={"batch_size": len(texts), "embedding_count": len(texts)},
				) as generation:
					response = client.models.embed_content(
						model=self.config.gemini_embedding_model,
						contents=texts,
						config=request_config,
					)
					generation.set_usage(getattr(response, "usage_metadata", None))
				response_embeddings = getattr(response, "embeddings", None)
				if response_embeddings is None or len(response_embeddings) != len(texts):
					raise EmbeddingError(
						"Embedding response count does not match the request"
					)
				vectors = [getattr(embedding, "values", None) for embedding in response_embeddings]
				if any(vector is None for vector in vectors):
					raise EmbeddingError("Embedding response is missing vector values")
				return _validate_embedding_matrix(vectors, len(texts))
			except EmbeddingError:
				raise
			except errors.APIError as error:
				status_code = getattr(error, "code", 0)
				is_transient = status_code == 429 or 500 <= status_code < 600
				if not is_transient:
					raise EmbeddingError(
						f"Google GenAI rejected the embedding request (HTTP {status_code})"
					) from error
				if attempt + 1 == attempts:
					raise EmbeddingError(
						f"Google GenAI embedding request failed after {attempts} attempts "
						f"(HTTP {status_code})"
					) from error
				logger.warning(
					"Transient embedding API error (HTTP %s); retrying attempt %d of %d",
					status_code,
					attempt + 2,
					attempts,
				)
			except Exception as error:
				if not self._is_transient_transport_error(error):
					raise EmbeddingError("Google GenAI embedding request failed") from error
				if attempt + 1 == attempts:
					raise EmbeddingError(
						f"Google GenAI embedding request failed after {attempts} attempts"
					) from error
				logger.warning(
					"Transient embedding transport failure; retrying attempt %d of %d",
					attempt + 2,
					attempts,
				)
			time.sleep(min(0.5 * (2**attempt), 4.0))
		raise EmbeddingError("Google GenAI embedding request failed")

	def _embed_texts(self, texts: Sequence[str], task_type: str) -> np.ndarray:
		if not texts:
			return np.empty((0, 0), dtype=np.float32)
		batch_size = self.config.rag_embedding_batch_size
		batches = (len(texts) + batch_size - 1) // batch_size
		logger.info("Embedding %d texts in %d request batches", len(texts), batches)
		results = [
			self._embed_batch(list(texts[start : start + batch_size]), task_type)
			for start in range(0, len(texts), batch_size)
		]
		dimension = results[0].shape[1]
		if any(result.shape[1] != dimension for result in results):
			raise EmbeddingError("Embedding dimensions changed between request batches")
		return np.ascontiguousarray(np.vstack(results), dtype=np.float32)

	def generate_document_embeddings(self, documents: Sequence[Document]) -> np.ndarray:
		"""Generate document-task vectors for policy chunks in bounded batches."""
		return self._embed_texts(
			[document.page_content for document in documents], "RETRIEVAL_DOCUMENT"
		)

	def generate_query_embedding(self, query: str) -> np.ndarray:
		"""Generate one retrieval-query vector in the document embedding space."""
		if not isinstance(query, str) or not query.strip():
			raise RetrievalError("Search query must not be empty")
		return self._embed_texts([query.strip()], "RETRIEVAL_QUERY")[0]


def generate_document_embeddings(
	documents: Sequence[Document],
	service: GeminiEmbeddingService | None = None,
	config: Settings = settings,
) -> np.ndarray:
	return (service or GeminiEmbeddingService(config)).generate_document_embeddings(documents)


def generate_query_embedding(
	query: str,
	service: GeminiEmbeddingService | None = None,
	config: Settings = settings,
) -> np.ndarray:
	return (service or GeminiEmbeddingService(config)).generate_query_embedding(query)


def _document_id_for_group(documents: Sequence[Document]) -> str:
	known_ids = {document.metadata.get("document_id") for document in documents}
	known_ids.discard(None)
	if len(known_ids) == 1:
		return str(next(iter(known_ids)))
	identity = "\n".join(
		f"{document.metadata.get('page', index + 1)}:{document.page_content}"
		for index, document in enumerate(documents)
	)
	source = str(documents[0].metadata.get("source", "document"))
	return hashlib.sha256(f"{source}\n{identity}".encode("utf-8")).hexdigest()[:20]


def split_text_into_chunks(
	documents: Sequence[Document],
	chunk_size: int | None = None,
	chunk_overlap: int | None = None,
	config: Settings = settings,
	document_id: str | None = None,
) -> list[Document]:
	"""Split each source page independently and add stable chunk metadata."""
	chunk_size = config.rag_chunk_size if chunk_size is None else chunk_size
	chunk_overlap = config.rag_chunk_overlap if chunk_overlap is None else chunk_overlap
	if chunk_size <= 0:
		raise ValueError("chunk_size must be greater than zero")
	if chunk_overlap < 0 or chunk_overlap >= chunk_size:
		raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
	groups: dict[tuple[Any, ...], list[Document]] = defaultdict(list)
	for document in documents:
		metadata = document.metadata
		key = (
			metadata.get("document_id") or document_id,
			metadata.get("source", "document"),
			metadata.get("total_pages"),
		)
		groups[key].append(document)

	chunks: list[Document] = []
	for group in groups.values():
		group_id = document_id or _document_id_for_group(group)
		if group[0].metadata.get("document_id"):
			group_id = str(group[0].metadata["document_id"])
		splitter = RecursiveCharacterTextSplitter(
			chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
			add_start_index=True,
		)
		chunk_index = 0
		for page_document in group:
			if not page_document.page_content.strip():
				continue
			for chunk in splitter.split_documents([page_document]):
				if not chunk.page_content.strip():
					continue
				chunk_index += 1
				metadata = dict(chunk.metadata)
				page = int(metadata.get("page", 1))
				metadata.update(
					{
						"document_id": group_id,
						"chunk_id": f"{group_id}_p{page}_c{chunk_index}",
						"chunk_index": chunk_index,
					}
				)
				chunks.append(Document(page_content=chunk.page_content, metadata=metadata))
	return chunks


class PolicyVectorStore:
	"""Request-local FAISS inner-product index over normalized embeddings."""

	def __init__(self, embedding_dim: int | None = None) -> None:
		if embedding_dim is not None and embedding_dim <= 0:
			raise ValueError("embedding_dim must be greater than zero")
		self._embedding_dim = embedding_dim
		self._index = faiss.IndexFlatIP(embedding_dim) if embedding_dim else None
		self._documents: list[Document] = []
		self._chunk_ids: set[str] = set()

	@property
	def indexed_vectors(self) -> int:
		return len(self._documents)

	@property
	def embedding_dim(self) -> int | None:
		return self._embedding_dim

	def add_documents(
		self, documents: Sequence[Document], embeddings: np.ndarray
	) -> int:
		if len(documents) == 0:
			if np.asarray(embeddings).size:
				raise ValueError("Embedding count does not match document count")
			return 0
		matrix = _validate_embedding_matrix(embeddings, len(documents))
		if self._embedding_dim is not None and matrix.shape[1] != self._embedding_dim:
			raise ValueError("Embedding dimension does not match the FAISS index")
		new_documents: list[Document] = []
		new_vectors: list[np.ndarray] = []
		new_ids: set[str] = set()
		for document, vector in zip(documents, matrix, strict=True):
			chunk_id = str(
				document.metadata.get("chunk_id")
				or hashlib.sha256(document.page_content.encode("utf-8")).hexdigest()
			)
			if chunk_id in self._chunk_ids or chunk_id in new_ids:
				continue
			new_documents.append(document)
			new_vectors.append(vector)
			new_ids.add(chunk_id)
		if not new_documents:
			return 0
		if self._embedding_dim is None:
			self._embedding_dim = int(matrix.shape[1])
			self._index = faiss.IndexFlatIP(self._embedding_dim)
		normalized = np.ascontiguousarray(np.vstack(new_vectors), dtype=np.float32)
		faiss.normalize_L2(normalized)
		assert self._index is not None
		self._index.add(normalized)
		self._documents.extend(new_documents)
		self._chunk_ids.update(new_ids)
		return len(new_documents)

	def search(
		self,
		query_embedding: np.ndarray,
		top_k: int = 5,
		minimum_similarity: float | None = None,
	) -> list[RetrievedClause]:
		if top_k <= 0:
			raise ValueError("top_k must be greater than zero")
		if minimum_similarity is not None and not -1 <= minimum_similarity <= 1:
			raise ValueError("minimum_similarity must be between -1 and 1")
		if self._index is None or not self._documents:
			return []
		query = _validate_embedding_matrix(np.asarray(query_embedding).reshape(1, -1), 1)
		if query.shape[1] != self._embedding_dim:
			raise ValueError("Query embedding dimension does not match the FAISS index")
		faiss.normalize_L2(query)
		scores, indices = self._index.search(query, min(top_k, len(self._documents)))
		results: list[RetrievedClause] = []
		for score, index in zip(scores[0], indices[0], strict=True):
			if index < 0 or index >= len(self._documents):
				continue
			similarity = float(np.clip(score, -1.0, 1.0))
			if minimum_similarity is not None and similarity < minimum_similarity:
				continue
			document = self._documents[int(index)]
			metadata = dict(document.metadata)
			results.append(
				RetrievedClause(
					rank=len(results) + 1,
					text=document.page_content,
					source=str(metadata.get("source", "")),
					page=int(metadata.get("page", 1)),
					chunk_id=str(metadata.get("chunk_id", "")),
					similarity_score=similarity,
					document_id=metadata.get("document_id"),
					total_pages=metadata.get("total_pages"),
					chunk_index=metadata.get("chunk_index"),
					start_index=metadata.get("start_index"),
					metadata=metadata,
				)
			)
		return results


def create_vector_store(embedding_dim: int | None = None) -> PolicyVectorStore:
	return PolicyVectorStore(embedding_dim=embedding_dim)


def retrieve_relevant_clauses(
	query: str,
	vector_store: PolicyVectorStore,
	k: int = 5,
	service: EmbeddingProvider | None = None,
	config: Settings = settings,
	minimum_similarity: float | None = None,
) -> list[RetrievedClause]:
	if not isinstance(query, str) or not query.strip():
		raise RetrievalError("Search query must not be empty")
	if k <= 0:
		raise RetrievalError("k must be greater than zero")
	if vector_store.indexed_vectors == 0:
		return []
	provider = service or GeminiEmbeddingService(config)
	with observability.span(
		"vector_retrieval",
		metadata={"operation": "vector_retrieval", "top_k": k},
	) as retrieval_span:
		query_embedding = provider.generate_query_embedding(query.strip())
		results = vector_store.search(
			query_embedding,
			top_k=k,
			minimum_similarity=(
				config.rag_min_similarity
				if minimum_similarity is None
				else minimum_similarity
			),
		)
		retrieval_span.update_metadata(result_count=len(results))
		return results


class PolicyRAGPipeline:
	"""Independent, in-memory RAG pipeline for one policy document at a time."""

	def __init__(
		self,
		config: Settings = settings,
		embedding_service: EmbeddingProvider | None = None,
	) -> None:
		self.config = config
		self._embedding_service = embedding_service or GeminiEmbeddingService(config)
		self._vector_store: PolicyVectorStore | None = None
		self._document_stats: DocumentStats | None = None
		self._pdf_text = ""

	def _document_id(self, pdf_path: str | Path) -> str:
		path = Path(pdf_path).expanduser()
		digest = hashlib.sha256()
		with path.open("rb") as pdf_file:
			for block in iter(lambda: pdf_file.read(1024 * 1024), b""):
				digest.update(block)
		return hashlib.sha256(
			f"{path.resolve()}:{digest.hexdigest()}".encode("utf-8")
		).hexdigest()[:20]

	def ingest_pdf(self, pdf_path: str | Path) -> DocumentStats:
		"""Build a complete new index and publish it only after ingestion succeeds."""
		self.clear()
		started_at = time.perf_counter()
		try:
			with observability.span(
				"document_extraction",
				metadata={"operation": "document_extraction"},
			) as extraction_span:
				page_documents = extract_pdf_text(pdf_path, self.config)
				extraction_span.update_metadata(
					page_count=len(page_documents),
					status="completed",
				)
			document_id = self._document_id(pdf_path)
			chunks = split_text_into_chunks(
				page_documents,
				config=self.config,
				document_id=document_id,
			)
			if not chunks:
				raise RAGError("The PDF produced no non-empty text chunks")
			embeddings = self._embedding_service.generate_document_embeddings(chunks)
			vector_store = create_vector_store(embedding_dim=embeddings.shape[1])
			indexed_vectors = vector_store.add_documents(chunks, embeddings)
			if indexed_vectors != len(chunks):
				raise RAGError("Not all policy chunks were added to the vector index")
			total_pages = int(page_documents[0].metadata["total_pages"])
			stats = DocumentStats(
				total_pages=total_pages,
				pages_with_text=sum(bool(document.page_content.strip()) for document in page_documents),
				chunks=len(chunks),
				indexed_vectors=indexed_vectors,
				embedding_dimensions=vector_store.embedding_dim,
				embedding_model=self.config.gemini_embedding_model,
				document_id=document_id,
				source=str(page_documents[0].metadata["source"]),
			)
			self._vector_store = vector_store
			self._document_stats = stats
			self._pdf_text = "\n\n".join(
				document.page_content
				for document in page_documents
				if document.page_content.strip()
			)
			logger.info(
				"Indexed %d chunks from %d pages in %.2f seconds",
				len(chunks),
				total_pages,
				time.perf_counter() - started_at,
			)
			return stats
		except Exception:
			self.clear()
			raise

	def retrieve(
		self, query: str, top_k: int | None = None
	) -> list[RetrievedClause]:
		if not isinstance(query, str) or not query.strip():
			raise RetrievalError("Search query must not be empty")
		if self._vector_store is None:
			raise RetrievalError("Ingest a policy PDF before retrieving clauses")
		started_at = time.perf_counter()
		results = retrieve_relevant_clauses(
			query,
			self._vector_store,
			k=self.config.rag_top_k if top_k is None else top_k,
			service=self._embedding_service,
			config=self.config,
		)
		logger.info("Retrieved %d clauses in %.3f seconds", len(results), time.perf_counter() - started_at)
		return results

	def get_document_stats(self) -> DocumentStats:
		if self._document_stats is not None:
			return self._document_stats
		return DocumentStats(
			total_pages=0,
			pages_with_text=0,
			chunks=0,
			indexed_vectors=0,
			embedding_dimensions=None,
			embedding_model=self.config.gemini_embedding_model,
		)

	def get_extracted_text(self) -> str:
		"""Return extracted page text from the current successful ingestion."""
		return self._pdf_text

	def clear(self) -> None:
		"""Release all document-specific index and metadata references."""
		self._vector_store = None
		self._document_stats = None
		self._pdf_text = ""
