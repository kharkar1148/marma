"""Local document-file decoding and PDF text extraction."""

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader

from marma.documents import ChunkDraft, chunk_text

DOCUMENT_SUFFIXES = frozenset({".md", ".markdown", ".txt", ".pdf"})
MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 50
MAX_PDF_TEXT_CHARS = 100_000


def _check_pdf_size(size: int) -> None:
    if size > MAX_PDF_BYTES:
        raise ValueError("PDF exceeds the 10 MiB limit. Export the relevant pages and retry.")


def read_document_file(stream: BinaryIO, filename: str) -> str | bytes:
    """Read PDF bytes with a size limit, or decode a supported text upload."""
    suffix = Path(filename).suffix.lower()
    if suffix not in DOCUMENT_SUFFIXES:
        raise ValueError("Supported document formats are .md, .markdown, .txt, and .pdf.")
    if suffix == ".pdf":
        data = stream.read(MAX_PDF_BYTES + 1)
        _check_pdf_size(len(data))
        return data
    try:
        return stream.read().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Document must be valid UTF-8 text.") from exc


def chunk_pdf(data: bytes) -> list[ChunkDraft]:
    """Extract embedded text with original one-based page numbers."""
    _check_pdf_size(len(data))
    if not data.startswith(b"%PDF-"):
        raise ValueError("Could not read the PDF. Check that the file is a valid PDF.")

    drafts: list[ChunkDraft] = []
    extracted_chars = 0
    with BytesIO(data) as stream:
        try:
            reader = PdfReader(stream)
            encrypted = reader.is_encrypted
            page_count = 0 if encrypted else len(reader.pages)
        except Exception as exc:
            raise ValueError("Could not read the PDF. Check that the file is a valid PDF.") from exc
        if encrypted:
            raise ValueError("Encrypted PDFs are unsupported. Upload an unencrypted copy.")
        if page_count > MAX_PDF_PAGES:
            raise ValueError(
                f"PDF exceeds the {MAX_PDF_PAGES}-page limit. Export the relevant pages and retry."
            )
        for index in range(page_count):
            page_number = index + 1
            try:
                text = reader.pages[index].extract_text()
            except Exception as exc:
                raise ValueError(f"Could not extract text from PDF page {page_number}.") from exc
            extracted_chars += len(text)
            if extracted_chars > MAX_PDF_TEXT_CHARS:
                raise ValueError(
                    f"PDF exceeds the {MAX_PDF_TEXT_CHARS:,}-character extracted text limit. "
                    "Export the relevant pages and retry."
                )
            drafts.extend(chunk_text(text, section=f"Page {page_number}"))

    if not drafts:
        raise ValueError(
            "PDF contains no extractable text. Run OCR before uploading a scanned PDF."
        )
    return drafts
