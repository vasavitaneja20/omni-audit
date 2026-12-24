"""Run the policy RAG pipeline offline or with explicit live Gemini embeddings."""

import argparse
import logging
from pathlib import Path
import sys
from typing import Sequence

from app.config import ConfigurationError, settings
from app.models.schemas import RetrievedClause
from app.rag import PolicyRAGPipeline, RAGError, split_text_into_chunks
from app.services.document_service import DocumentProcessingError, extract_pdf_text


DEFAULT_PDF = (
	Path(__file__).resolve().parents[1]
	/ "sample_data"
	/ "policies"
	/ "sample_security_policy.pdf"
)
DEFAULT_QUERIES = (
	"How should passwords be displayed to users?",
	"What personal information must be protected?",
	"Is user consent required before collecting personal data?",
	"How should credit card numbers be displayed?",
	"What should happen after prolonged user inactivity?",
	"What information should not appear in application error messages?",
	"What are the accessibility requirements for input fields?",
)
EXPECTED_QUERY_PAGES: dict[str, set[int]] = {
	DEFAULT_QUERIES[0]: {1},
	DEFAULT_QUERIES[1]: {2},
	DEFAULT_QUERIES[2]: {3},
	DEFAULT_QUERIES[3]: {4},
	DEFAULT_QUERIES[4]: {5},
	DEFAULT_QUERIES[5]: {7},
	DEFAULT_QUERIES[6]: {8},
}


def calculate_retrieval_metrics(
	results_by_query: dict[str, Sequence[RetrievedClause]],
	expected_pages: dict[str, set[int]] = EXPECTED_QUERY_PAGES,
) -> dict[str, float]:
	"""Calculate hit rates and reciprocal rank for known page-level labels."""
	if not expected_pages:
		return {"hit_rate_at_1": 0.0, "hit_rate_at_3": 0.0, "mrr": 0.0}
	hits_at_1 = 0
	hits_at_3 = 0
	reciprocal_ranks: list[float] = []
	for query, relevant_pages in expected_pages.items():
		results = results_by_query.get(query, ())
		relevant_ranks = [
			rank
			for rank, result in enumerate(results, start=1)
			if result.page in relevant_pages
		]
		hits_at_1 += bool(relevant_ranks and relevant_ranks[0] == 1)
		hits_at_3 += bool(relevant_ranks and relevant_ranks[0] <= 3)
		reciprocal_ranks.append(1.0 / relevant_ranks[0] if relevant_ranks else 0.0)
	query_count = len(expected_pages)
	return {
		"hit_rate_at_1": hits_at_1 / query_count,
		"hit_rate_at_3": hits_at_3 / query_count,
		"mrr": sum(reciprocal_ranks) / query_count,
	}


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Policy PDF path")
	parser.add_argument("--query", help="Run only this natural-language query")
	parser.add_argument(
		"--top-k", type=int, default=settings.rag_top_k, help="Maximum results per query"
	)
	parser.add_argument(
		"--live",
		action="store_true",
		help="Call Google GenAI for real embeddings and run semantic retrieval",
	)
	return parser.parse_args(argv)


def _print_result(rank: int, result: RetrievedClause) -> None:
	preview = " ".join(result.text.split())
	if len(preview) > 220:
		preview = f"{preview[:217]}..."
	print(
		f"  {rank}. score={result.similarity_score:.4f} "
		f"source={result.source} page={result.page} chunk={result.chunk_id}"
	)
	print(f"     {preview}")


def run(argv: list[str] | None = None) -> int:
	args = _arguments(argv)
	if args.top_k <= 0:
		print("Error: --top-k must be greater than zero", file=sys.stderr)
		return 2
	logging.basicConfig(level=settings.log_level.upper(), format="%(levelname)s %(message)s")
	try:
		if not args.live:
			pages = extract_pdf_text(args.pdf)
			chunks = split_text_into_chunks(pages, config=settings)
			print("Mode: OFFLINE preview (no embeddings or retrieval results generated)")
			print(f"PDF: {args.pdf}")
			print(
				f"Pages: {pages[0].metadata['total_pages']}; "
				f"pages with text: {sum(bool(page.page_content.strip()) for page in pages)}; "
				f"chunks: {len(chunks)}"
			)
			print("Pass --live to request actual Google Gemini embeddings and search.")
			return 0

		pipeline = PolicyRAGPipeline()
		stats = pipeline.ingest_pdf(args.pdf)
		print("Mode: LIVE Google GenAI embeddings")
		print(f"PDF: {args.pdf}")
		print(
			f"Pages: {stats.total_pages}; pages with text: {stats.pages_with_text}; "
			f"chunks/vectors: {stats.chunks}/{stats.indexed_vectors}; "
			f"dimensions: {stats.embedding_dimensions}; model: {stats.embedding_model}"
		)
		queries = [args.query] if args.query else list(DEFAULT_QUERIES)
		results_by_query: dict[str, Sequence[RetrievedClause]] = {}
		for query in queries:
			results = pipeline.retrieve(query, top_k=args.top_k)
			results_by_query[query] = results
			print(f"\nQuery: {query}")
			if not results:
				print("  No results met the configured retrieval criteria.")
			for rank, result in enumerate(results, start=1):
				_print_result(rank, result)
		if args.query is None:
			metrics = calculate_retrieval_metrics(results_by_query)
			print("\nObserved live retrieval evaluation (page-level relevance):")
			print(f"  Hit Rate@1: {metrics['hit_rate_at_1']:.3f}")
			print(f"  Hit Rate@3: {metrics['hit_rate_at_3']:.3f}")
			print(f"  MRR:        {metrics['mrr']:.3f}")
		return 0
	except (ConfigurationError, DocumentProcessingError, RAGError, OSError, ValueError) as error:
		print(f"Pipeline error: {error}", file=sys.stderr)
		return 1


if __name__ == "__main__":
	raise SystemExit(run())