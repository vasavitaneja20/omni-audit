from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import (
	DecodedStreamObject,
	DictionaryObject,
	NameObject,
)

from app.config import Settings
from app.services.document_service import (
	PDFExtractionError,
	PDFValidationError,
	clean_extracted_text,
	extract_pdf_text,
	validate_pdf,
)


def _write_text_pdf(path: Path, pages: list[str], password: str | None = None) -> None:
	writer = PdfWriter()
	for page_text in pages:
		page = writer.add_blank_page(width=612, height=792)
		font = DictionaryObject(
			{
				NameObject("/Type"): NameObject("/Font"),
				NameObject("/Subtype"): NameObject("/Type1"),
				NameObject("/BaseFont"): NameObject("/Helvetica"),
			}
		)
		page[NameObject("/Resources")] = DictionaryObject(
			{
				NameObject("/Font"): DictionaryObject(
					{NameObject("/F1"): writer._add_object(font)}
				)
			}
		)
		commands = ["BT /F1 12 Tf 48 744 Td 16 TL"]
		for line in page_text.splitlines():
			escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
			commands.append(f"({escaped}) Tj T*")
		commands.append("ET")
		content = DecodedStreamObject()
		content.set_data("\n".join(commands).encode("latin-1"))
		page[NameObject("/Contents")] = writer._add_object(content)
	if password:
		writer.encrypt(password)
	with path.open("wb") as pdf_file:
		writer.write(pdf_file)


def test_extracts_pages_with_human_readable_page_metadata(tmp_path: Path) -> None:
	pdf_path = tmp_path / "policy.pdf"
	_write_text_pdf(pdf_path, ["1. Authentication\nMask passwords.", "2. Privacy\nProtect personal data."])

	documents = extract_pdf_text(pdf_path)

	assert [document.metadata["page"] for document in documents] == [1, 2]
	assert all(document.metadata["total_pages"] == 2 for document in documents)
	assert all(document.metadata["source"] == "policy.pdf" for document in documents)
	assert "1. Authentication" in documents[0].page_content
	assert "2. Privacy" in documents[1].page_content


def test_preserves_empty_pages_and_original_page_numbers(tmp_path: Path) -> None:
	pdf_path = tmp_path / "with_blank_page.pdf"
	_write_text_pdf(pdf_path, ["1. First clause", "", "3. Third clause"])

	documents = extract_pdf_text(pdf_path)

	assert [document.metadata["page"] for document in documents] == [1, 2, 3]
	assert documents[1].page_content == ""
	assert documents[2].page_content == "3. Third clause"


def test_textless_pdf_explains_ocr_limitation(tmp_path: Path) -> None:
	pdf_path = tmp_path / "blank.pdf"
	_write_text_pdf(pdf_path, ["", ""])

	with pytest.raises(PDFExtractionError, match="require OCR"):
		extract_pdf_text(pdf_path)


def test_cleaning_preserves_paragraphs_and_clause_text() -> None:
	cleaned = clean_extracted_text(
		"  4.2\tPassword masking\r\n\r\n\x00All passwords   MUST remain masked.\x01  "
	)

	assert cleaned == "4.2 Password masking\n\nAll passwords MUST remain masked."


def test_validate_pdf_rejects_missing_empty_and_non_file_paths(tmp_path: Path) -> None:
	with pytest.raises(PDFValidationError, match="does not exist"):
		validate_pdf(tmp_path / "missing.pdf")

	empty_file = tmp_path / "empty.pdf"
	empty_file.touch()
	with pytest.raises(PDFValidationError, match="empty"):
		validate_pdf(empty_file)

	with pytest.raises(PDFValidationError, match="regular file"):
		validate_pdf(tmp_path)


@pytest.mark.parametrize("contents", [b"not a PDF", b"%PDF-1.4\ntruncated"])
def test_validate_pdf_rejects_invalid_or_corrupted_files(
	tmp_path: Path, contents: bytes
) -> None:
	pdf_path = tmp_path / "invalid.pdf"
	pdf_path.write_bytes(contents)

	with pytest.raises(PDFValidationError, match="valid readable PDF"):
		validate_pdf(pdf_path)


def test_validate_pdf_rejects_password_protected_document(tmp_path: Path) -> None:
	pdf_path = tmp_path / "encrypted.pdf"
	_write_text_pdf(pdf_path, ["Confidential policy"], password="test-password")

	with pytest.raises(PDFValidationError, match="Password-protected"):
		validate_pdf(pdf_path)


def test_validate_pdf_enforces_configured_size_and_page_limits(tmp_path: Path) -> None:
	pdf_path = tmp_path / "two_pages.pdf"
	_write_text_pdf(pdf_path, ["Page one", "Page two"])

	with pytest.raises(PDFValidationError, match="size limit"):
		validate_pdf(pdf_path, Settings(pdf_max_size_mb=0.000001))
	with pytest.raises(PDFValidationError, match="configured limit is 1"):
		validate_pdf(pdf_path, Settings(pdf_max_pages=1))
	assert validate_pdf(pdf_path, Settings(pdf_max_pages=2)) == 2