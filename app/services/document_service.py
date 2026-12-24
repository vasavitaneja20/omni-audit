"""PDF validation, page-wise text extraction, and conservative cleanup."""

import logging
from pathlib import Path
import re
import unicodedata

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.config import Settings, settings


logger = logging.getLogger(__name__)


class DocumentProcessingError(ValueError):
	"""Base exception for policy document processing failures."""


class PDFValidationError(DocumentProcessingError):
	"""Raised when an input is not an acceptable readable PDF."""


class PDFExtractionError(DocumentProcessingError):
	"""Raised when a valid PDF contains no extractable text or a page fails."""


def _path_for_pdf(pdf_path: str | Path) -> Path:
	try:
		path = Path(pdf_path).expanduser()
	except TypeError as error:
		raise PDFValidationError("PDF path must be a filesystem path") from error
	if not path.exists():
		raise PDFValidationError("PDF file does not exist")
	if not path.is_file():
		raise PDFValidationError("PDF path must refer to a regular file")
	try:
		file_size = path.stat().st_size
	except OSError as error:
		raise PDFValidationError("PDF file cannot be accessed") from error
	if file_size == 0:
		raise PDFValidationError("PDF file is empty")
	return path


def _open_reader(path: Path, config: Settings) -> tuple[PdfReader, int]:
	max_bytes = int(config.pdf_max_size_mb * 1024 * 1024)
	try:
		if path.stat().st_size > max_bytes:
			raise PDFValidationError(
				f"PDF exceeds the configured {config.pdf_max_size_mb:g} MB size limit"
			)
		with path.open("rb") as pdf_file:
			reader = PdfReader(pdf_file, strict=False)
			if reader.is_encrypted:
				raise PDFValidationError("Password-protected PDFs are not supported")
			total_pages = len(reader.pages)
			if total_pages == 0:
				raise PDFValidationError("PDF must contain at least one page")
			if total_pages > config.pdf_max_pages:
				raise PDFValidationError(
					f"PDF has {total_pages} pages; configured limit is {config.pdf_max_pages}"
				)
		return reader, total_pages
	except PDFValidationError:
		raise
	except (OSError, EOFError, PdfReadError, ValueError) as error:
		raise PDFValidationError("File is not a valid readable PDF") from error


def validate_pdf(pdf_path: str | Path, config: Settings = settings) -> int:
	"""Validate a PDF and return its page count."""
	path = _path_for_pdf(pdf_path)
	_, total_pages = _open_reader(path, config)
	return total_pages


def clean_extracted_text(text: str) -> str:
	"""Normalize whitespace and control characters without rewriting content."""
	if not isinstance(text, str):
		raise TypeError("Extracted PDF text must be a string")
	text = text.replace("\r\n", "\n").replace("\r", "\n")
	text = "".join(
		character
		for character in text
		if character in "\n\t" or unicodedata.category(character) not in {"Cc", "Cf"}
	)
	text = re.sub(r"[^\S\n]+", " ", text)
	text = re.sub(r" *\n *", "\n", text)
	text = re.sub(r"\n{3,}", "\n\n", text)
	return text.strip()


def extract_pdf_text(
	pdf_path: str | Path, config: Settings = settings
) -> list[Document]:
	"""Extract each PDF page into a metadata-preserving LangChain Document."""
	path = _path_for_pdf(pdf_path)
	total_pages = validate_pdf(path, config)
	source = re.sub(r"[\x00-\x1f\x7f]", "", path.name) or "policy.pdf"
	documents: list[Document] = []
	pages_with_text = 0
	try:
		with path.open("rb") as pdf_file:
			reader = PdfReader(pdf_file, strict=False)
			for page_number, page in enumerate(reader.pages, start=1):
				try:
					text = clean_extracted_text(page.extract_text() or "")
				except (PdfReadError, OSError, ValueError, TypeError) as error:
					raise PDFExtractionError(
						f"Could not extract text from PDF page {page_number}"
					) from error
				if text:
					pages_with_text += 1
				documents.append(
					Document(
						page_content=text,
						metadata={
							"source": source,
							"page": page_number,
							"total_pages": total_pages,
						},
					)
				)
	except PDFExtractionError:
		raise
	except (OSError, EOFError, PdfReadError, ValueError) as error:
		raise PDFExtractionError("Could not read text from the PDF") from error
	if pages_with_text == 0:
		raise PDFExtractionError(
			"PDF contains no extractable text; it may be scanned and require OCR, "
			"which is not supported"
		)
	logger.info(
		"Extracted text from %d of %d PDF pages", pages_with_text, total_pages
	)
	return documents
