"""Command-line interface for marma.

``marma init`` bootstraps a local memory database and prints a ready-to-paste
MCP host configuration. ``marma demo`` seeds a throwaway database with sample
lessons and shows recall in action, so a new user sees value without writing
code first.
"""

import argparse
import asyncio
import json
import os
import sqlite3
import sys
from collections.abc import Callable, Coroutine, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

from marma.document_files import DOCUMENT_SUFFIXES, read_document_file
from marma.embedders import HashingEmbedder
from marma.engine import MarmaEngine
from marma.errors import ConfigurationError, DocumentTokenLimitExceeded, MarmaError
from marma.factory import create_engine
from marma.formatting import format_recall, format_trigger
from marma.models import DocumentKind, DocumentProcessingStats, Scope
from marma.protocols import EmbeddingProvider, LLMProvider
from marma.providers import build_embedding_provider, build_llm_provider
from marma.providers.openai import DEFAULT_EMBEDDING_DIMENSIONS
from marma.settings import MarmaSettings
from marma.stores.sqlite import SQLiteStore

DEFAULT_TENANT = "me"
DEFAULT_APP = "opencode"

DEMO_MEMORIES: tuple[tuple[str, str], ...] = (
    ("working in this repository", "use uv, not pip, to manage Python dependencies"),
    ("running the test suite", "run `make test`; it wraps pytest with the project flags"),
    ("deploying to staging", "run the migrations first, or the deploy fails"),
    ("the staging deploy fails at the migrate step", "check for a pending schema lock"),
    ("adding a new dependency", "prefer the library already vendored in this repo"),
    ("writing a commit message", "use conventional commits, for example feat: or fix:"),
    ("formatting or linting code", "run `make lint`; it uses ruff"),
    ("touching the auth module", "update the migration and OpenAPI schema together"),
    ("the user asks for a refund over $500", "require manager approval before issuing it"),
    ("a customer in the EU asks to cancel", "follow the 14-day withdrawal policy"),
)

DEMO_QUERIES: tuple[str, ...] = (
    "we need to deploy to staging",
    "how do I run the tests here?",
    "what should I use to manage python dependencies?",
)


class _UnusedLLM:
    """Stand-in used by commands that never make an extraction call."""

    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
        max_completion_tokens: int | None = None,
    ) -> T:
        raise MarmaError("This command does not call the LLM")


def _data_dir() -> Path:
    override = os.environ.get("XDG_DATA_HOME")
    base = Path(override) if override else Path.home() / ".local" / "share"
    return base / "marma"


def default_db_path() -> Path:
    override = os.environ.get("MARMA_DB_PATH")
    return Path(override).expanduser() if override else _data_dir() / "memory.db"


def _resolve_db(raw: str | None) -> Path:
    return Path(raw).expanduser() if raw else default_db_path()


def _demo_db_path(raw: str | None, offline: bool) -> Path:
    if raw:
        return Path(raw).expanduser()
    return _data_dir() / ("demo-hash.db" if offline else "demo-live.db")


def _scope_from_args(args: argparse.Namespace) -> Scope:
    return Scope(
        tenant_id=args.tenant,
        user_id=args.user,
        app_id=args.app,
        namespace=args.namespace,
    )


def _add_scope_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tenant", default=DEFAULT_TENANT, help="tenant id (default: me)")
    parser.add_argument("--user", default=None, help="optional user id")
    parser.add_argument("--app", default=DEFAULT_APP, help="app id (default: opencode)")
    parser.add_argument("--namespace", default="default", help="namespace (default: default)")


def _server_env(db: Path, scope: Scope, settings: MarmaSettings) -> dict[str, str]:
    env = {
        "MARMA_DB_PATH": str(db),
        "MARMA_PROVIDER": settings.provider,
        "MARMA_LLM_MODEL": settings.llm_model,
        "MARMA_EMBEDDING_MODEL": settings.embedding_model,
        "MARMA_DOCUMENT_TOKEN_LIMIT": str(settings.document_token_limit),
        "MARMA_MCP_TENANT_ID": scope.tenant_id,
    }
    if settings.base_url is not None:
        env["MARMA_BASE_URL"] = settings.base_url
    if settings.embedding_dimensions is not None:
        env["MARMA_EMBEDDING_DIMENSIONS"] = str(settings.embedding_dimensions)
    if scope.user_id is not None:
        env["MARMA_MCP_USER_ID"] = scope.user_id
    if scope.app_id is not None:
        env["MARMA_MCP_APP_ID"] = scope.app_id
    if scope.namespace != "default":
        env["MARMA_MCP_NAMESPACE"] = scope.namespace
    return env


def _host_config(host: str, db: Path, scope: Scope, settings: MarmaSettings) -> str:
    payload: dict[str, object]
    env = _server_env(db, scope, settings)
    if host == "opencode":
        if settings.api_key is not None:
            env = {"MARMA_API_KEY": "{env:MARMA_API_KEY}", **env}
        payload = {
            "mcp": {
                "servers": {
                    "marma": {
                        "type": "local",
                        "command": ["marma-mcp"],
                        "environment": env,
                    }
                }
            }
        }
    else:
        payload = {
            "mcpServers": {
                "marma": {
                    "command": "marma-mcp",
                    "env": env,
                }
            }
        }
    return json.dumps(payload, indent=2)


def _reset_sqlite(db: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        path = Path(f"{db}{suffix}")
        if path.exists():
            path.unlink()


class _ProbeResult(BaseModel):
    ok: bool


async def _probe(llm: LLMProvider, embedder: EmbeddingProvider) -> str | None:
    """Run one embedding and one short structured completion."""
    try:
        await embedder.embed(["ping"])
        await llm.extract(
            messages=[
                {"role": "system", "content": "Reply with ok=true."},
                {"role": "user", "content": "ping"},
            ],
            response_model=_ProbeResult,
            max_completion_tokens=64,
        )
    except Exception as exc:
        return str(exc) or type(exc).__name__
    return None


async def cmd_init(args: argparse.Namespace) -> int:
    settings = MarmaSettings()
    try:
        embedder = build_embedding_provider(settings)
        llm = build_llm_provider(settings)
    except ConfigurationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    db = _resolve_db(args.db)
    dimensions = embedder.dimensions
    try:
        store = SQLiteStore(
            db, embedding_model=settings.embedding_model, dimensions=dimensions
        )
    except ConfigurationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    await store.close()

    scope = _scope_from_args(args)
    print(f"Created memory database at {db}")
    print(f"  provider        : {settings.provider}")
    print(f"  embedding model : {settings.embedding_model} ({dimensions} dims)")
    print(
        f"  scope           : tenant={scope.tenant_id!r} "
        f"app={scope.app_id!r} namespace={scope.namespace!r}"
    )
    if settings.api_key is None:
        if settings.provider == "openai":
            print("\nAPI key: not set (using MARMA_BASE_URL without authentication)")
        else:
            print("\nAPI key: not set (LiteLLM will use provider environment variables)")
    else:
        print("\nAPI key: detected")

    print("\nChecking provider connectivity...")
    probe_error = await _probe(llm, embedder)
    if probe_error is None:
        print("probe: ok")
    else:
        print(f"probe: failed - {probe_error}", file=sys.stderr, flush=True)

    print(f"\nAdd this to your {args.host} MCP config:\n")
    print(_host_config(args.host, db, scope, settings))
    if args.host != "opencode":
        if settings.api_key is not None:
            print(
                "\nSet MARMA_API_KEY in the server's environment (or add it to the "
                '`env` block) before starting the host.'
            )
        else:
            print("\nNo API key is required for this keyless configuration.")
    print("\nNext: run `marma demo` to see recall in action.")
    return 0 if probe_error is None else 1


async def cmd_demo(args: argparse.Namespace) -> int:
    settings = MarmaSettings()
    offline = args.offline
    offline_reason: str | None = None
    embedder: EmbeddingProvider
    if offline:
        embedder = HashingEmbedder()
        model = f"hash-{embedder.dimensions}"
    else:
        try:
            embedder = build_embedding_provider(settings)
            model = settings.embedding_model
        except ConfigurationError as exc:
            offline = True
            offline_reason = str(exc)
            embedder = HashingEmbedder()
            model = f"hash-{embedder.dimensions}"
    db = _demo_db_path(args.db, offline)
    if not args.db:
        _reset_sqlite(db)

    store = SQLiteStore(db, embedding_model=model, dimensions=embedder.dimensions)
    engine = MarmaEngine(store=store, llm=_UnusedLLM(), embedder=embedder)
    scope = Scope(tenant_id="demo", user_id=None, app_id="marma-demo", namespace="demo")
    mode = "offline bag-of-words" if offline else f"live ({model})"
    try:
        print(f"marma demo - {mode}\n  database: {db}\n")
        if offline_reason is not None:
            print(f"  using offline embedder: {offline_reason}\n")
        before = await engine.recall(scope, DEMO_QUERIES[0], limit=3)
        print(f'Before seeding, recall({DEMO_QUERIES[0]!r}):')
        print(format_recall(before, style="markdown") if before else "  (no matches)\n")

        ids = await engine.import_memories(scope, DEMO_MEMORIES)
        print(f"Seeded {len(ids)} lesson(s).\n")

        for query in DEMO_QUERIES:
            hits = await engine.recall(scope, query, limit=3)
            print(f"recall({query!r}):")
            print(format_recall(hits, style="markdown") if hits else "  (no matches)")
            print()
    finally:
        await engine.close()
    return 0


async def cmd_recall(args: argparse.Namespace) -> int:
    db = _resolve_db(args.db)
    engine = create_engine(db_path=db)
    try:
        hits = await engine.recall(_scope_from_args(args), args.query, limit=args.limit)
    finally:
        await engine.close()
    print(format_recall(hits, style=args.style) if hits else "No matching memories.")
    return 0


def _admin_engine(db: Path) -> MarmaEngine:
    """Open the local store for commands that never call an LLM or embedder."""
    settings = MarmaSettings()
    model = settings.embedding_model
    dimensions = settings.embedding_dimensions or DEFAULT_EMBEDDING_DIMENSIONS
    if db.exists():
        try:
            connection = sqlite3.connect(db)
            try:
                rows = dict(connection.execute("SELECT key, value FROM meta").fetchall())
            finally:
                connection.close()
            model = rows.get("embedding_model", model)
            dimensions = int(rows.get("dimensions", dimensions))
        except (sqlite3.Error, ValueError):
            pass
    store = SQLiteStore(db, embedding_model=model, dimensions=dimensions)
    return MarmaEngine(
        store=store,
        llm=_UnusedLLM(),
        embedder=HashingEmbedder(dimensions),
    )


def _document_files(raw_inputs: Sequence[str]) -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for raw in raw_inputs:
        path = Path(raw).expanduser()
        if path.is_dir():
            for candidate in sorted(path.rglob("*")):
                if not candidate.is_file():
                    continue
                if candidate.suffix.lower() not in DOCUMENT_SUFFIXES:
                    continue
                relative = candidate.relative_to(path).with_suffix("").as_posix()
                files.append((candidate, relative.replace("/", "-")))
        elif path.is_file():
            if path.suffix.lower() not in DOCUMENT_SUFFIXES:
                raise ConfigurationError(
                    f"Unsupported document type {path.suffix!r}. "
                    "Supported formats are .md, .markdown, .txt, and .pdf."
                )
            files.append((path, path.stem))
        else:
            raise ConfigurationError(f"Document path not found: {raw}")
    if not files:
        raise ConfigurationError("No Markdown, text, or PDF files found.")
    return files


async def cmd_docs_add(args: argparse.Namespace) -> int:
    files = _document_files(args.paths)
    if len(files) > 1 and (args.title or args.key):
        raise ConfigurationError("--title and --key can only be used with a single document.")
    db = _resolve_db(args.db)
    engine = create_engine(db_path=db)
    scope = _scope_from_args(args)
    effective_at = (
        datetime.fromisoformat(args.effective_at) if args.effective_at else None
    )
    kind = DocumentKind(args.kind)
    try:
        for path, default_key in files:
            title = args.title if args.title else path.stem.replace("-", " ").replace("_", " ")
            key = args.key or default_key
            try:
                with path.open("rb") as stream:
                    content = read_document_file(stream, path.name)
                result = await engine.ingest_document(
                    scope,
                    title=title,
                    text=content if isinstance(content, str) else None,
                    pdf=content if isinstance(content, bytes) else None,
                    document_key=key,
                    kind=kind,
                    source_uri=str(path),
                    effective_at=effective_at,
                )
            except (OSError, ValueError, DocumentTokenLimitExceeded) as exc:
                raise ConfigurationError(f"{path}: {exc}") from exc
            print(
                f"{path}: {result.status} {result.document_key} "
                f"({result.document_id}) "
                f"created={len(result.created)} "
                f"superseded={len(result.superseded)} "
                f"unchanged={len(result.unchanged)}"
            )
            if result.stats is not None:
                print(f"  processed: {format_document_stats(result.stats)}")
    finally:
        await engine.close()
    return 0


async def cmd_docs_list(args: argparse.Namespace) -> int:
    db = _resolve_db(args.db)
    engine = _admin_engine(db)
    try:
        documents = await engine.list_documents(_scope_from_args(args))
    finally:
        await engine.close()
    if not documents:
        print("No documents.")
        return 0
    for document in documents:
        print(
            f"{document.document_key}\t{document.kind.value}\t"
            f"{document.title}\t{rules_label(document.rule_count)}\t{document.document_id}"
        )
    return 0


def rules_label(count: int) -> str:
    return f"{count} rule" if count == 1 else f"{count} rules"


def format_document_stats(stats: DocumentProcessingStats) -> str:
    estimated = "estimated " if stats.token_usage_estimated else ""
    return (
        f"{stats.chunks_processed}/{stats.chunks_total} chunks, "
        f"{stats.procedures_extracted} procedures, "
        f"{stats.llm_calls} LLM calls, "
        f"{estimated}{stats.total_tokens} tokens "
        f"({stats.prompt_tokens} prompt, {stats.completion_tokens} completion, "
        f"{stats.embedding_tokens} embedding), "
        f"{stats.embedding_calls} embedding calls ({stats.embedded_texts} texts), "
        f"{stats.duration_seconds:.2f}s"
    )


async def cmd_docs_show(args: argparse.Namespace) -> int:
    db = _resolve_db(args.db)
    engine = _admin_engine(db)
    scope = _scope_from_args(args)
    try:
        document = await engine.get_document(scope, args.document_id)
        if document is None:
            print(f"Document not found: {args.document_id}", file=sys.stderr)
            return 1
        chunks = await engine.list_document_chunks(scope, document.id)
        memories = await engine.list_document_memories(scope, document.id)
        print(
            f"{document.title} [{document.kind.value}] "
            f"{document.document_key} ({document.id})"
        )
        print(f"  status: {document.status}")
        if document.error:
            print(f"  error: {document.error}")
        print(f"  ingested_at: {document.ingested_at.isoformat()}")
        if document.effective_at is not None:
            print(f"  effective_at: {document.effective_at.isoformat()}")
        if document.source_uri:
            print(f"  source_uri: {document.source_uri}")
        print(f"  chunks: {len(chunks)}")
        print(f"  rules: {len(memories)}")
        if document.stats is not None:
            print(f"  processed: {format_document_stats(document.stats)}")
        for record in memories:
            print(
                f"  - [{record.status.value}] {record.id} "
                f"({record.rule_key or 'no rule_key'}): "
                f"{format_trigger(record.trigger_condition)}: {record.lesson}"
            )
    finally:
        await engine.close()
    return 0


async def cmd_docs_remove(args: argparse.Namespace) -> int:
    db = _resolve_db(args.db)
    engine = _admin_engine(db)
    try:
        result = await engine.forget_document(_scope_from_args(args), args.document_id)
    finally:
        await engine.close()
    print(
        f"Removed {result.document_id}: deleted {result.memories_deleted} "
        f"document-only memories, removed {result.evidence_removed} evidence links."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="marma",
        description="Procedural memory for AI agents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser(
        "init", help="Create a local memory database and print host config"
    )
    init_parser.add_argument("--db", help="database path (default: ~/.local/share/marma/memory.db)")
    init_parser.add_argument(
        "--host",
        choices=("opencode", "claude", "cursor"),
        default="opencode",
        help="host to print config for (default: opencode)",
    )
    _add_scope_args(init_parser)
    init_parser.set_defaults(func=cmd_init)

    demo_parser = subparsers.add_parser(
        "demo", help="Seed a demo database and show recall in action"
    )
    demo_parser.add_argument("--db", help="database path (default: a throwaway demo database)")
    demo_parser.add_argument(
        "--offline",
        action="store_true",
        help="use the deterministic hash embedder instead of the configured provider",
    )
    demo_parser.set_defaults(func=cmd_demo)

    recall_parser = subparsers.add_parser("recall", help="Search memory for a query")
    recall_parser.add_argument("query", help="situation or question to search for")
    recall_parser.add_argument("--db", help="database path")
    recall_parser.add_argument("--limit", type=int, default=5, help="maximum hits (default: 5)")
    recall_parser.add_argument(
        "--style",
        choices=("xml", "markdown"),
        default="xml",
        help="output format (default: xml)",
    )
    _add_scope_args(recall_parser)
    recall_parser.set_defaults(func=cmd_recall)

    docs_parser = subparsers.add_parser(
        "docs", help="Manage document sources and their procedures"
    )
    docs_subparsers = docs_parser.add_subparsers(dest="docs_command", required=True)

    add_parser = docs_subparsers.add_parser("add", help="Ingest a file or folder as a document")
    add_parser.add_argument("paths", nargs="+", help="Markdown, text, or PDF files or folders")
    add_parser.add_argument("--db", help="database path")
    add_parser.add_argument("--title", help="document title (single document only)")
    add_parser.add_argument(
        "--key", help="document label (single document only)"
    )
    add_parser.add_argument(
        "--kind",
        choices=tuple(kind.value for kind in DocumentKind),
        default=DocumentKind.SOP.value,
        help="document kind (default: sop)",
    )
    add_parser.add_argument("--effective-at", help="ISO-8601 effective date for this source")
    _add_scope_args(add_parser)
    add_parser.set_defaults(func=cmd_docs_add)

    list_parser = docs_subparsers.add_parser("list", help="List stored document sources")
    list_parser.add_argument("--db", help="database path")
    _add_scope_args(list_parser)
    list_parser.set_defaults(func=cmd_docs_list)

    show_parser = docs_subparsers.add_parser("show", help="Show a document and its current rules")
    show_parser.add_argument("document_id", help="document source id")
    show_parser.add_argument("--db", help="database path")
    _add_scope_args(show_parser)
    show_parser.set_defaults(func=cmd_docs_show)

    remove_parser = docs_subparsers.add_parser(
        "remove", help="Remove a document source and rules supported only by it"
    )
    remove_parser.add_argument("document_id", help="document source id")
    remove_parser.add_argument("--db", help="database path")
    _add_scope_args(remove_parser)
    remove_parser.set_defaults(func=cmd_docs_remove)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = cast(Callable[[argparse.Namespace], Coroutine[Any, Any, int]], args.func)
    try:
        return asyncio.run(handler(args))
    except ConfigurationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
