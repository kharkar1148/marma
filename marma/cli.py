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
import sys
from collections.abc import Callable, Coroutine, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

from marma.embedders import HashingEmbedder
from marma.engine import MarmaEngine
from marma.errors import ConfigurationError, MarmaError
from marma.factory import create_engine
from marma.formatting import format_recall
from marma.models import Scope
from marma.protocols import EmbeddingProvider
from marma.providers import build_embedding_provider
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


def _server_env(db: Path, scope: Scope, api_key: str) -> dict[str, str]:
    env = {
        "OPENAI_API_KEY": api_key,
        "MARMA_DB_PATH": str(db),
        "MARMA_MCP_TENANT_ID": scope.tenant_id,
    }
    if scope.user_id is not None:
        env["MARMA_MCP_USER_ID"] = scope.user_id
    if scope.app_id is not None:
        env["MARMA_MCP_APP_ID"] = scope.app_id
    if scope.namespace != "default":
        env["MARMA_MCP_NAMESPACE"] = scope.namespace
    return env


def _host_config(host: str, db: Path, scope: Scope) -> str:
    payload: dict[str, object]
    if host == "opencode":
        payload = {
            "mcp": {
                "servers": {
                    "marma": {
                        "type": "local",
                        "command": ["marma-mcp"],
                        "environment": _server_env(db, scope, "{env:OPENAI_API_KEY}"),
                    }
                }
            }
        }
    else:
        payload = {
            "mcpServers": {
                "marma": {
                    "command": "marma-mcp",
                    "env": _server_env(db, scope, "sk-..."),
                }
            }
        }
    return json.dumps(payload, indent=2)


def _reset_sqlite(db: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        path = Path(f"{db}{suffix}")
        if path.exists():
            path.unlink()


async def cmd_init(args: argparse.Namespace) -> int:
    settings = MarmaSettings()
    db = _resolve_db(args.db)
    dimensions = settings.embedding_dimensions or DEFAULT_EMBEDDING_DIMENSIONS
    try:
        store = SQLiteStore(db, embedding_model=settings.embedding_model, dimensions=dimensions)
    except ConfigurationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    await store.close()

    scope = _scope_from_args(args)
    print(f"Created memory database at {db}")
    print(f"  embedding model : {settings.embedding_model} ({dimensions} dims)")
    print(
        f"  scope           : tenant={scope.tenant_id!r} "
        f"app={scope.app_id!r} namespace={scope.namespace!r}"
    )
    if settings.llm_api_key is None and settings.embedding_api_key is None:
        print(
            "\n! No API key found. Set OPENAI_API_KEY (or MARMA_LLM_API_KEY and "
            "MARMA_EMBEDDING_API_KEY) before agents use memory."
        )
    else:
        print("\nAPI key: detected")
    print(f"\nAdd this to your {args.host} MCP config:\n")
    print(_host_config(args.host, db, scope))
    print("\nNext: run `marma demo` to see recall in action.")
    return 0


async def cmd_demo(args: argparse.Namespace) -> int:
    settings = MarmaSettings()
    offline = args.offline or settings.embedding_api_key is None
    db = _demo_db_path(args.db, offline)
    if not args.db:
        _reset_sqlite(db)

    embedder: EmbeddingProvider
    if offline:
        embedder = HashingEmbedder()
        model = f"hash-{embedder.dimensions}"
    else:
        embedder = build_embedding_provider(settings)
        model = settings.embedding_model

    store = SQLiteStore(db, embedding_model=model, dimensions=embedder.dimensions)
    engine = MarmaEngine(store=store, llm=_UnusedLLM(), embedder=embedder)
    scope = Scope(tenant_id="demo", user_id=None, app_id="marma-demo", namespace="demo")
    mode = "offline bag-of-words" if offline else f"live ({model})"
    try:
        print(f"marma demo - {mode}\n  database: {db}\n")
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
