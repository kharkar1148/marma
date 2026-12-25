# marma

**Marma is a self-updating memory layer for AI agents.** When your app sends it conversations,
events, or documents, Marma extracts reusable lessons and reconciles them with existing
memories—adding, refining, superseding, or leaving them unchanged as appropriate—then recalls
relevant lessons later. Your application chooses what to send and recall. The engine uses a `MemoryStore` protocol, with SQLite as the included backend; custom stores can be wired in by implementing the protocol. It works with OpenAI, LiteLLM, and compatible LLM and embedding providers.

## What it can be used for

Marma is a building block, not a ready-made assistant. An application can use it to learn
from completed work, retrieve relevant lessons when a new situation comes up, or extract
cited procedures from policies and runbooks. The application decides what to send to Marma
and when to use the recalled lessons.

See [suggested use cases](docs/use-cases.md) for patterns, boundaries, and runnable examples.
The examples include [event-triggered advice](examples/event_triggered_advice.py) and
[learning from a completed outcome](examples/learn_from_outcome.py).

If you want to click around before writing code, there is a local demo UI: set up the
project as described in [Install](#install), configure `MARMA_API_KEY` (or a keyless
endpoint) as in [Configure](#configure), then run `make run-ui` and open the console in
your browser. It is a development and example tool with no authentication; see
[Development](#development) for details.

## Install

`marma` is not on PyPI yet. Install it from a local checkout or directly from a
release tag:

```bash
# pip, pinned to a released git tag (recommended)
pip install "marma @ git+https://github.com/kharkar1148/marma.git@v0.1.1"

# or Poetry, in your application's project
poetry add "git+https://github.com/kharkar1148/marma.git@v0.1.1"

# or from a local checkout, in editable mode
pip install -e /path/to/marma
```

Requires Python 3.13+. There is nothing else to set up: SQLite ships with Python, and the database file is created on first use. The only required secret is `MARMA_API_KEY`, unless you use a keyless local endpoint.

## Try the CLI

```bash
marma init   # create a database and print MCP host configuration
marma demo   # see memory and recall in action; offline without an embedding API key
```

## Configure

`marma` reads its settings from environment variables. `MARMA_API_KEY` is the only required secret for the default provider.

| Variable | Purpose | Default |
| --- | --- | --- |
| `MARMA_PROVIDER` | `openai` or `litellm` | `openai` |
| `MARMA_API_KEY` | API key for chat and embeddings. Required for `openai` unless `MARMA_BASE_URL` is set; optional for keyless endpoints | unset |
| `MARMA_BASE_URL` | OpenAI-compatible endpoint, LiteLLM proxy, or local server | provider default |
| `MARMA_LLM_MODEL` | Chat model | `gpt-6-luna` |
| `MARMA_EMBEDDING_MODEL` | Embedding model | `text-embedding-3-small` |
| `MARMA_EMBEDDING_DIMENSIONS` | Embedding size | `1536` for `openai`; required for `litellm` |
| `MARMA_DOCUMENT_TOKEN_LIMIT` | Hard token budget per document source across LLM and embedding calls | `1000000` |
| `MARMA_DB_PATH` | SQLite database file | `data/marma.db` |

To create `envs/.env` from the bundled template, run `make env` and fill in
`MARMA_API_KEY`. The models and remaining settings default to the values above.

### LiteLLM and keyless local models

Install the optional LiteLLM support with `pip install 'marma[litellm]'`. Then set
`MARMA_PROVIDER=litellm` and prefix the model names with the provider. For a local
Ollama server no API key is needed, and `MARMA_EMBEDDING_DIMENSIONS` is required:

```bash
MARMA_PROVIDER=litellm
MARMA_LLM_MODEL=ollama/llama3.1
MARMA_EMBEDDING_MODEL=ollama/nomic-embed-text
MARMA_EMBEDDING_DIMENSIONS=768
```

LiteLLM also reads provider-native keys such as `ANTHROPIC_API_KEY` when
`MARMA_API_KEY` is unset. To route through a LiteLLM proxy, set `MARMA_BASE_URL` to the
proxy URL (with `MARMA_PROVIDER=litellm` or `openai`). One `MARMA_PROVIDER` and one
`MARMA_BASE_URL` apply to both chat and embeddings; separate providers for the two roles
are not currently supported.

`marma init` includes these non-secret provider settings in the MCP config it prints, so
the MCP process uses the same provider, endpoint, models, and embedding dimensions you
configured. Re-run `marma init` after changing them.

The database records the embedding model and dimensions when it is created. Opening it later with different values raises a `ConfigurationError`, so vectors from different models never mix. Use a new database path when you change embedding models.

Marma applies pending SQLite schema migrations automatically when the engine opens the database. Back up the database before upgrading Marma to a release that changes its schema.

## Quickstart

```python
import asyncio

from marma import Scope, create_engine, format_recall


async def main() -> None:
    engine = create_engine()  # reads MARMA_* environment variables
    scope = Scope(tenant_id="acme", app_id="support-bot")

    await engine.remember(scope, "Refunds over $500 need manager approval before they are issued.")

    hits = await engine.recall(scope, "customer wants a large refund")
    print(format_recall(hits))  # paste into a system prompt

    await engine.close()


asyncio.run(main())
```

`format_recall` returns an empty string when nothing matches, so it's safe to append unconditionally. Pass `style="markdown"` for a Markdown block instead of XML.

For an explicit save that should not be dropped by salience filtering, use
`await engine.store_memory(scope, text)`. Explicit saves create one specific memory by
default. Pass `generalize=True` to let the same enrichment call also propose a bounded,
generic rule; Marma reconciles that rule separately at the same scope and links it to the
specific memory that supports it.

### Document-backed procedures (experimental)

Ingest an SOP, policy, or note to extract procedures with source citations. Sources
are stored independently, and their text is retained for citations. The CLI and local demo
accept `.md`, `.markdown`, `.txt`, and PDFs with embedded text. Pass each file path
explicitly to `marma docs add`.

```bash
marma docs add refund-policy.md --key refund-policy --kind policy --title "Refund Policy"
marma docs add handbook.pdf --kind policy
marma docs list
marma docs show <document_id>
marma docs remove <document_id>
```

```python
result = await engine.ingest_document(
    scope,
    title="Refund Policy",
    text="## Refunds\nRefunds over $500 require manager approval.",
    document_key="refund-policy",
    kind=DocumentKind.POLICY,
)
hits = await engine.recall(scope, "customer wants a refund")
print(format_recall(hits))  # includes <source ...> citations with quote/section
```

PDF text is extracted in a local subprocess and stored in chunks labeled by page. PDF
ingestion is supported on Linux and macOS. On Windows, run Marma in WSL or upload the
extracted text as a `.txt` file. Uploads are limited to 10 MiB, 50 pages, and 100,000
extracted characters. Marma checks `MARMA_DOCUMENT_TOKEN_LIMIT` before sending any chunks
to the configured provider. Export the relevant pages if a PDF exceeds a limit. Marma
does not perform OCR.

Use `schedule_document(...)` to run provider calls in the background and poll the document
status. See the [adoption guide](docs/adopting-marma.md) for Python PDF uploads and usage stats.
The local demo console (`make run-ui`) also has a Documents tab for uploading and querying
sources. It is a development and example tool with no authentication; do not run it in
production or expose it to untrusted networks.

## Using marma in your app

Create the engine once per process, and set `MARMA_API_KEY` in the environment before the app starts (not needed for keyless endpoints).

### Async app (FastAPI, Starlette, aiohttp)

Await the engine methods directly in your handlers:

```python
# memory.py
from marma import create_engine

engine = create_engine()  # reads MARMA_* from the environment
```

```python
# in a request handler
from marma import Scope, format_recall
from memory import engine

async def chat(user_id: str, message: str) -> str:
    scope = Scope(tenant_id="acme", user_id=user_id, app_id="support-bot")

    hits = await engine.recall(scope, message, limit=5)
    system_prompt = base_prompt + "\n\n" + format_recall(hits)

    reply = await call_llm(system_prompt, message)  # your LLM call

    # Only remember outcomes worth learning, not every message:
    # await engine.remember(scope, "Refund approved after manager review.")
    return reply
```

Stop the engine when the app shuts down:

```python
await engine.close()
```

For synchronous frameworks (Flask, Django, or scripts), run Marma's async calls on a
background event loop. See the [adoption guide](docs/adopting-marma.md) for a sync example
and deployment notes.

## Events

Structured events from your app go through the same pipeline as free text:

```python
from marma import EventPayload

await engine.ingest_event(
    EventPayload(
        scope=scope,
        event_type="deploy_failed",
        data={"env": "staging", "step": "migrate", "exit_code": 1},
    )
)
```

Routine event types (`heartbeat`, `ping`, `poll`, `page_view`) are skipped without an LLM call.

## Scopes and isolation

Every read and write takes a `Scope(tenant_id, user_id, app_id, namespace)`. The SQLite store
matches all four fields when retrieving memories, so one database can hold separate memory
sets for different tenants, users, apps, or environments. For example, a support agent can
use a different scope from a personal assistant, or each customer can have a separate tenant.

```python
scope = Scope(
    tenant_id="acme",       # top-level owner: company, team, or project (required)
    user_id="alice",        # person inside the tenant (optional)
    app_id="support-bot",   # application or agent (optional)
    namespace="default",    # extra partition (optional)
)
```

- **Tenant** is the top-level account. Required, and the usual boundary between customers
  or projects.
- **User** identifies a person inside that tenant. Leave it unset for tenant-wide memory.
- **App id** separates different applications or agents in the same tenant.
- **Namespace** is a free-form partition for anything else, such as environments.

For example, a query scoped to `acme/alice/support-bot` does not retrieve records scoped to
`acme/bob/support-bot`, `beta/alice/support-bot`, or `acme/alice/marketing-bot`.

Scopes are a data-partitioning mechanism, **not an authorization boundary**. Your application
must decide which scopes each caller is allowed to use.

The MCP server maps these fields to `MARMA_MCP_TENANT_ID`, `MARMA_MCP_USER_ID`,
`MARMA_MCP_APP_ID`, and `MARMA_MCP_NAMESPACE`; see [docs/mcp.md](docs/mcp.md).

## Lifetimes

- When the LLM marks a lesson as temporary and sets `ttl_seconds`, it's stored as a short-term memory that expires after that many seconds.
- Lessons without a TTL are long-term and never expire on their own.

## Maintenance

Run these periodically (for example from a cron job):

```python
report = await engine.consolidate()  # expire, merge near-duplicates, decay stale rules
deleted = await engine.prune()  # remove old expired, superseded, and retired records
```

Both accept an optional `scope` to limit them to one scope.

## MCP server

Marma includes a local [Model Context Protocol](https://modelcontextprotocol.io) server, so
agents in OpenCode, Claude Desktop, Cursor, and other MCP hosts can use memory as tools.
Install the `mcp` extra and run `marma-mcp` (or `python -m marma.mcp`):

```bash
pip install "marma[mcp] @ git+https://github.com/kharkar1148/marma.git@v0.1.1"
```

Configure the host with an absolute `MARMA_DB_PATH` and a memory scope. The server provides
tools for recall, advice, writing memories, document ingestion, and maintenance. See the
[MCP guide](docs/mcp.md) for host-specific setup and the full tool reference.

## Customizing

`create_engine` accepts optional overrides for the database path, providers, and tuning:

```python
from marma import MaintenanceConfig, RankingConfig, SalienceGate, create_engine

engine = create_engine(
    db_path="support.db",
    salience=SalienceGate(min_text_length=40, min_candidate_salience=0.5),
    ranking=RankingConfig(half_life_days=14),
    maintenance=MaintenanceConfig(merge_threshold=0.95),
)
```

Pass `llm=` or `embedder=` to use your own provider implementation. Any object with the matching `extract` or `embed` method works.

`MarmaEngine` accepts a `MemoryStore` implementation. `create_engine()` currently creates
the built-in SQLite store; custom backends can be wired in when constructing the engine.
Document ingestion and removal require a single backend that implements both
`MemoryStore` and `TransactionalDocumentStore`. Both built-in stores implement these
interfaces.

## Evaluations

`marma` ships with an evaluation harness covering five behavior layers: extraction,
reconciliation, document procedure compilation, recall, and advice. The deterministic
replay suite runs offline and needs no API key:

```bash
make eval
```

This runs every dataset case against committed replay cassettes and a local
hashing embedder, so it is deterministic and safe to run in CI. It checks the
engine, not the model.

To measure the real configured model, run:

```bash
make eval-live
```

And after an intentional prompt or model change, refresh the replay cassettes:

```bash
make eval-record
```

Reports are written to `evals/results/` as JSON and Markdown, and thresholds are
defined in [`evals/config.toml`](evals/config.toml). See
[`evals/README.md`](evals/README.md) for datasets, metrics, CLI flags, and how to
add cases.

## Development

```bash
make env                 # create envs/.env from the template
poetry install
make check               # ruff, mypy, and pytest
```

Run individual tools with `make lint`, `make typecheck`, or `make test`. Start
the demo UI with `make run-ui`. The `examples/ui` console is a local demo only, with no
authentication; do not use it in production or expose it to a network.

### Releases

Record user-facing changes in the [changelog](CHANGELOG.md). Before tagging a release,
run `make check` and `make eval`. Use the version's changelog entry as the GitHub release
description and link to the comparison with the previous release tag.

The package version is derived from the git tag at build time by
[`poetry-dynamic-versioning`](https://github.com/mtkennerly/poetry-dynamic-versioning).
Release tags must look like `v0.1.0` (a `v` followed by a three-part version).
Pre-release tags must look like `v0.1.0-dev1`; the number is required. A tag
without one (`v0.1.0-dev`) is ignored, because it would serialize to `0.1.0`
and be indistinguishable from the release.

For example, the `v0.1.0` release was tagged and built like this:

```bash
git tag -a v0.1.0 -m "v0.1.0"
git push origin v0.1.0

poetry build                       # produces marma-0.1.0.tar.gz / .whl
pip install "marma @ git+https://github.com/kharkar1148/marma.git@v0.1.0"
```

For local testing, either install an untagged commit or use a dev tag:

```bash
# Untagged commit: 0.1.0.post2.dev0+3779705
pip install "marma @ git+https://github.com/kharkar1148/marma.git@<commit-sha>"

# Dev tag: 0.1.0.dev1
git tag -a v0.1.0-dev1 -m "v0.1.0-dev1"
pip install "marma @ git+https://github.com/kharkar1148/marma.git@v0.1.0-dev1"
```

If a release tag and a dev tag point at the same commit, the release tag wins.
Note that PEP 440 sorts `0.1.0.dev1` before the `0.1.0` release, so pip will not
"upgrade" from `0.1.0` to `0.1.0.dev1` unless you pass `--force-reinstall`.

### SQLite schema migrations

Schema migrations live in `marma/stores/migrations/versions/` and are applied automatically by `create_engine()` when it opens the database. To add a migration, update the SQLAlchemy table definitions, generate a revision with `poetry run alembic revision --autogenerate -m "describe change"`, then review and test the generated migration. Alembic autogeneration does not manage the FTS5 virtual table; migrations that change it need explicit SQL operations.


## Data, license, and disclaimer

Text you submit—memories, events, document contents, and recall or advice queries—is sent
to the configured LLM and embedding provider. A proxy or LiteLLM routing service may
forward it to another provider. Review that provider's data retention and processing
terms, and assess any consent, contractual, or regulatory requirements (such as data
residency or retention) before sending sensitive or regulated information. The SQLite
database is not encrypted. See the [adoption guide](docs/adopting-marma.md) for more on
privacy and operations.

Distributed under the MIT License; see [`LICENSE`](LICENSE).

I built Marma as a personal experiment to learn about AI memory, and currently use it
non-commercially. This describes my use of the project, not a restriction on use under the
MIT License.

**Disclaimer:** This is an experimental open-source project provided free of charge ("as is"). In accordance with §§ 521, 523, 524 BGB, liability is limited to intent and gross negligence. Users configure their own third-party LLM API keys and manage their own local SQLite databases; the author(s) assume no responsibility for API costs, data loss, or outputs/advice generated by third-party language models.
