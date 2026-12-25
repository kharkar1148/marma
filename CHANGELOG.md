# Changelog

## v0.2.0 — PDF document ingestion

- Ingest PDFs with embedded text through the CLI, the local demo UI, or the Python API.
  In Python, pass `pdf=pdf_bytes` to `ingest_document()` or `schedule_document()`.
- Source citations include the original PDF page number, so you can find the supporting
  text in the document.
- Marma extracts PDF text in a local subprocess and checks the document token budget
  before making provider calls. PDF ingestion is supported on Linux and macOS. On
  Windows, run Marma in WSL or upload the extracted text as a `.txt` file.
- Upload unencrypted PDFs with embedded text. Each file is limited to 10 MiB, 50 pages,
  and 100,000 extracted characters. Marma does not perform OCR.

```sh
marma docs add handbook.pdf --kind policy
```

[PDF support in PR #16](https://github.com/kharkar1148/marma/pull/16) ·
[Full changelog since v0.1.1](https://github.com/kharkar1148/marma/compare/v0.1.1...v0.2.0)
