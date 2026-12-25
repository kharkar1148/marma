"""Standalone PDF parser. The host starts this file in an isolated interpreter."""

from __future__ import annotations

import json
import os
import signal
import sys
from collections.abc import Sequence
from io import BytesIO
from types import FrameType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pypdf import PageObject

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 50
MAX_PDF_TEXT_CHARS = 100_000
# JSON's ASCII escapes can take twelve bytes per character.
MAX_WORKER_OUTPUT = 12 * MAX_PDF_TEXT_CHARS + 4096
MAX_WORKER_MEMORY = 256 * 1024 * 1024
MAX_WORKER_CPU_SECONDS = 8


class PDFInputError(ValueError):
    """An input error whose message is safe to return to the caller."""


def _limit_resources() -> None:
    import resource

    def limit(kind: int, maximum: int) -> None:
        soft, hard = resource.getrlimit(kind)
        maximum = min(value for value in (maximum, soft, hard) if value != resource.RLIM_INFINITY)
        resource.setrlimit(kind, (maximum, maximum))

    limit(resource.RLIMIT_CORE, 0)
    limit(resource.RLIMIT_CPU, MAX_WORKER_CPU_SECONDS)
    limit(resource.RLIMIT_FSIZE, MAX_WORKER_OUTPUT)
    if sys.platform == "darwin":
        # macOS does not provide an enforceable RLIMIT_AS for this worker.
        def check_memory(_signum: int, _frame: FrameType | None) -> None:
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > MAX_WORKER_MEMORY:
                os._exit(1)

        signal.signal(signal.SIGALRM, check_memory)
        signal.setitimer(signal.ITIMER_REAL, 0.05, 0.05)
    else:
        limit(resource.RLIMIT_AS, MAX_WORKER_MEMORY)


def _read_pages(data: bytes) -> list[str]:
    from pypdf import PdfReader, apply_configuration

    if len(data) > MAX_PDF_BYTES or not data.startswith(b"%PDF-"):
        raise PDFInputError("Could not read the PDF. Check that the file is a valid PDF.")
    with (
        BytesIO(data) as stream,
        apply_configuration(
            maximum_declared_stream_length=MAX_PDF_BYTES,
            array_based_stream_maximum_output_length=MAX_PDF_BYTES,
            ascii85_maximum_output_length=MAX_PDF_BYTES,
            brotli_maximum_output_length=MAX_PDF_BYTES,
            jbig2_maximum_output_length=MAX_PDF_BYTES,
            lzw_maximum_output_length=MAX_PDF_BYTES,
            run_length_maximum_output_length=MAX_PDF_BYTES,
            zlib_maximum_output_length=MAX_PDF_BYTES,
            stream_decoding_work_maximum_length=3 * MAX_PDF_BYTES,
            stream_parsing_work_maximum_count=250_000,
            page_tree_maximum_page_entries=5_000,
            jbig2dec_binary=None,
        ),
    ):
        try:
            reader = PdfReader(stream)
            encrypted = reader.is_encrypted
            page_count = 0 if encrypted else len(reader.pages)
        except MemoryError:
            raise
        except Exception:
            raise PDFInputError(
                "Could not read the PDF. Check that the file is a valid PDF."
            ) from None
        if encrypted:
            raise PDFInputError("Encrypted PDFs are unsupported. Upload an unencrypted copy.")
        if page_count > MAX_PDF_PAGES:
            raise PDFInputError(
                f"PDF exceeds the {MAX_PDF_PAGES}-page limit. Export the relevant pages and retry."
            )
        return _extract_page_text(reader.pages, page_count)


def _extract_page_text(pages: Sequence[PageObject], page_count: int) -> list[str]:
    result: list[str] = []
    extracted_chars = 0
    for index in range(page_count):
        try:
            text = pages[index].extract_text()
        except MemoryError:
            raise
        except Exception:
            raise PDFInputError(f"Could not extract text from PDF page {index + 1}.") from None
        extracted_chars += len(text)
        if extracted_chars > MAX_PDF_TEXT_CHARS:
            raise PDFInputError(
                f"PDF exceeds the {MAX_PDF_TEXT_CHARS:,}-character extracted text limit. "
                "Export the relevant pages and retry."
            )
        result.append(text)
    return result


def _main() -> None:
    _limit_resources()
    try:
        try:
            data = sys.stdin.buffer.read(MAX_PDF_BYTES + 1)
            response: list[str] | dict[str, str] = _read_pages(data)
        except PDFInputError as exc:
            response = {"error": str(exc)}
        json.dump(response, sys.stdout)
    finally:
        if sys.platform == "darwin":
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, signal.SIG_IGN)


if __name__ == "__main__":
    _main()
