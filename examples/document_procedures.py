"""Ingest a versioned policy document and recall cited procedures.

Run from the repo root:

    poetry run python examples/document_procedures.py
    poetry run python examples/document_procedures.py --db data/document-procedures.db

The script stores a sample Refund Policy v1, recalls its procedures with citations,
then ingests a v2 that changes the approval threshold and removes the timing rule.
The output shows superseded/retired counts and the citations returned by recall.

Settings come from envs/.env (or .env at the repo root) when present, otherwise from
the process environment. Without ``--db`` the example uses a temporary SQLite file.
"""

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

from marma import (
    DocumentIngestResult,
    DocumentKind,
    MarmaEngine,
    MarmaSettings,
    Scope,
    create_engine,
    format_recall,
)
from marma.errors import MarmaError

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = next(
    (path for path in (ROOT / "envs" / ".env", ROOT / ".env") if path.exists()), None
)
SCOPE = Scope(tenant_id="demo", app_id="document-procedures", namespace="example")

POLICY_V1 = """# Refund Policy
## Approval
Refunds over $500 require manager approval.
## Timing
Refunds are processed within 5 business days.
"""

POLICY_V2 = """# Refund Policy
## Approval
Refunds over $1000 require manager approval.
"""


def _print_result(label: str, result: DocumentIngestResult) -> None:
    print(f"{label}")
    print(f"  status={result.status} version={result.version} document_id={result.document_id}")
    print(
        f"  created={len(result.created)} unchanged={len(result.unchanged)} "
        f"superseded={len(result.superseded)} retired={len(result.retired)}"
    )


async def _show_recall(engine: MarmaEngine, label: str) -> None:
    hits = await engine.recall(SCOPE, "customer requests a refund", limit=3)
    print(f"\n{label}")
    print(format_recall(hits, style="markdown") if hits else "  (no matches)")
    for hit in hits:
        evidence = next(
            (
                item
                for item in hit.evidence
                if item.origin_kind == "document"
                and item.document_id is not None
                and item.chunk_id is not None
            ),
            None,
        )
        if evidence is None:
            continue
        source = await engine.read_source(
            SCOPE, evidence.document_id or "", evidence.chunk_id or ""
        )
        if source is not None:
            document, chunk = source
            print(
                f"\n  cited source: {document.title} v{document.version} "
                f"§{chunk.section}: {chunk.text}"
            )
            break


async def run_example(settings: MarmaSettings, db_path: Path) -> int:
    engine = create_engine(settings, db_path=db_path)
    try:
        print(f"Using database: {db_path}\n")

        v1 = await engine.ingest_document(
            SCOPE,
            title="Refund Policy",
            text=POLICY_V1,
            document_key="refund-policy",
            kind=DocumentKind.POLICY,
        )
        _print_result("1. Ingested Refund Policy v1", v1)
        await _show_recall(engine, "Recall with v1:")

        v2 = await engine.ingest_document(
            SCOPE,
            title="Refund Policy",
            text=POLICY_V2,
            document_key="refund-policy",
            kind=DocumentKind.POLICY,
        )
        _print_result(
            "2. Ingested Refund Policy v2 ($500 -> $1000, timing rule removed)", v2
        )
        await _show_recall(
            engine, "Recall with v2 (changed rule superseded, removed rule retired):"
        )

        documents = await engine.list_documents(SCOPE)
        for summary in documents:
            print(
                f"\nLatest document: {summary.title} v{summary.version} "
                f"({summary.rule_count} active rules, id={summary.document_id})"
            )
    finally:
        await engine.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ingest and update a policy document, then recall cited procedures."
    )
    parser.add_argument(
        "--db",
        help="SQLite database path (default: a temporary file for this run)",
    )
    args = parser.parse_args()
    settings = MarmaSettings(_env_file=ENV_FILE)

    def run(db_path: Path) -> int:
        try:
            return asyncio.run(run_example(settings, db_path))
        except MarmaError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    if args.db:
        return run(Path(args.db).expanduser())
    with tempfile.TemporaryDirectory(prefix="marma-documents-example-") as temp_dir:
        return run(Path(temp_dir) / "policies.db")


if __name__ == "__main__":
    raise SystemExit(main())
