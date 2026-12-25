"""Local document-file decoding and PDF text extraction."""

import asyncio
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryFile
from threading import BoundedSemaphore
from typing import BinaryIO

from marma._pdf_worker import MAX_PDF_BYTES as MAX_PDF_BYTES
from marma._pdf_worker import MAX_PDF_PAGES, MAX_PDF_TEXT_CHARS, MAX_WORKER_OUTPUT
from marma.documents import ChunkDraft, chunk_text
from marma.errors import PDFWorkersBusy

DOCUMENT_SUFFIXES = frozenset({".md", ".markdown", ".txt", ".pdf"})
PDF_WORKER_TIMEOUT = 10
MAX_PDF_WORKERS = 2
_PDF_WORKER = Path(__file__).with_name("_pdf_worker.py").resolve()
_pdf_slots = BoundedSemaphore(MAX_PDF_WORKERS)
_pdf_executor = ThreadPoolExecutor(max_workers=MAX_PDF_WORKERS, thread_name_prefix="marma-pdf")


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


async def chunk_pdf(data: bytes) -> list[ChunkDraft]:
    """Extract text in a bounded subprocess and retain one-based page numbers."""
    _check_pdf_size(len(data))
    if not data.startswith(b"%PDF-"):
        raise ValueError("Could not read the PDF. Check that the file is a valid PDF.")
    if os.name != "posix":
        raise ValueError("PDF extraction requires a POSIX host. Upload extracted text instead.")
    if not _pdf_slots.acquire(blocking=False):
        raise PDFWorkersBusy("All PDF extraction workers are busy. Retry shortly.")
    try:
        worker = _pdf_executor.submit(_extract_pdf_pages, data)
    except RuntimeError:
        _pdf_slots.release()
        raise
    # Cancelled callers must keep their slot until the subprocess has been reaped.
    worker.add_done_callback(lambda _: _pdf_slots.release())
    pages = await asyncio.wrap_future(worker)
    drafts = [
        replace(draft, page=page)
        for page, page_text in enumerate(pages, start=1)
        for draft in chunk_text(page_text, section=f"Page {page}")
    ]
    if not drafts:
        raise ValueError(
            "PDF contains no extractable text. Run OCR before uploading a scanned PDF."
        )
    return drafts


def _extract_pdf_pages(data: bytes) -> list[str]:
    # A private, size-limited file keeps child output from growing in parent memory.
    try:
        with TemporaryFile() as output:
            subprocess.run(
                [sys.executable, "-I", str(_PDF_WORKER)],
                input=data,
                stdout=output,
                stderr=subprocess.DEVNULL,
                timeout=PDF_WORKER_TIMEOUT,
                env={},
                check=True,
            )
            output.seek(0)
            result = output.read(MAX_WORKER_OUTPUT + 1)
    except subprocess.TimeoutExpired:
        raise ValueError("PDF extraction timed out. Export the relevant pages and retry.") from None
    except subprocess.CalledProcessError:
        raise ValueError("PDF extraction failed or exceeded its resource limits.") from None
    except OSError:
        raise ValueError("Could not start the PDF extraction worker.") from None

    invalid_output = "The PDF extraction worker returned an invalid response."
    if len(result) > MAX_WORKER_OUTPUT:
        raise ValueError(invalid_output)
    try:
        response = json.loads(result)
    except (ValueError, RecursionError):
        raise ValueError(invalid_output) from None
    if isinstance(response, dict) and isinstance(response.get("error"), str):
        raise ValueError(response["error"])
    if (
        not isinstance(response, list)
        or len(response) > MAX_PDF_PAGES
        or not all(isinstance(page, str) for page in response)
        or sum(map(len, response)) > MAX_PDF_TEXT_CHARS
    ):
        raise ValueError(invalid_output)
    return list(response)
