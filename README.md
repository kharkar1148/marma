# marma

A framework-agnostic memory layer for AI agents and LLM applications. `marma` turns any text or event — chat messages, app events, documents, notes, or anything else you can describe — into reusable procedural lessons (`trigger_condition -> lesson`), stores them in a single SQLite file, and recalls the relevant lessons when a similar situation comes up, so your agent can apply past experience instead of starting from zero.

Marma uses an LLM to extract lessons and reconcile new information with existing memories, and embeddings to retrieve the relevant ones later. It works with OpenAI and any OpenAI-compatible endpoint, including Ollama, Groq, and OpenRouter.

## Install

`marma` is not on PyPI yet. Install it from a local checkout or directly from a
release tag:

```bash
# pip, pinned to a released git tag (recommended)
pip install "marma @ git+https://github.com/kharkar1148/marma.git@v0.1.0"

# or Poetry, in your application's project
poetry add "git+https://github.com/kharkar1148/marma.git@v0.1.0"

# or from a local checkout, in editable mode
pip install -e /path/to/marma
```

Requires Python 3.13+. There is nothing else to set up: SQLite ships with Python, and the database file is created on first use. The only required secret is `OPENAI_API_KEY`.

## Configure

`marma` reads its settings from environment variables. Only the API key is required.

| Variable | Purpose | Default |
| --- | --- | --- |
| `MARMA_LLM_API_KEY` | API key for extraction and reconciliation | falls back to `OPENAI_API_KEY` |
| `MARMA_LLM_MODEL` | Chat model | `gpt-6-luna` |
| `MARMA_LLM_BASE_URL` | OpenAI-compatible endpoint (Ollama, Groq, OpenRouter, ...) | OpenAI |
| `MARMA_EMBEDDING_API_KEY` | API key for embeddings | falls back to `OPENAI_API_KEY` |
| `MARMA_EMBEDDING_MODEL` | Embedding model | `text-embedding-3-small` |
| `MARMA_EMBEDDING_BASE_URL` | OpenAI-compatible endpoint for embeddings | OpenAI |
| `MARMA_EMBEDDING_DIMENSIONS` | Embedding size, if the model supports choosing it | `1536` for the default OpenAI model |
| `MARMA_DOCUMENT_TOKEN_LIMIT` | Hard token budget per document source across LLM and embedding calls | `1000000` |
| `MARMA_DB_PATH` | SQLite database file | `data/marma.db` |

To create `envs/.env` from the bundled template, run `make env` and fill in
`OPENAI_API_KEY`. Only that key is required; the models default to the values
above, and the remaining settings are optional overrides.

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

Drop an SOP, policy, contract, or note into marma to extract cited procedures. Every upload
is an independent source; Marma does not compare document versions or skip repeated content.
Extracted procedures go through the normal memory reconciliation flow, which can match them
to existing memories. Source text is retained for citations. Document support currently
accepts `.md`/`.markdown`/`.txt` text (no PDF/OCR yet).

```bash
marma docs add refund-policy.md --key refund-policy --kind policy --title "Refund Policy"
marma docs list
marma docs show <document_id>
marma docs remove <document_id>
```

```python
# inside an async function, with engine = create_engine()
from marma import DocumentKind, Scope, format_recall

scope = Scope(tenant_id="acme", app_id="support-bot")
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

Recall hits carry active `evidence` links; agents can read cited passages with
`read_source(document_id, chunk_id)` or inspect `list_documents()` over MCP. The MCP tool
`ingest_document(title, text, ...)` accepts text only; file/folder ingestion and
`forget_document` stay CLI/admin-only.

Document processing involves per-chunk LLM extraction and can take a while, so uploads
can run in the background with `await engine.schedule_document(...)`. It stores the source
and chunks immediately and returns `status="scheduled"`; poll `get_document()` or
`list_documents()` for the source's `status` and `error`:

| Status | Meaning |
| --- | --- |
| `pending` | Source and chunks are stored, waiting to start |
| `processing` | Chunk compilation, embedding, and reconciliation are running |
| `ready` | Processing finished (ingested or no procedures found) |
| `failed` | Processing raised an error; `error` has the message |

Repeated uploads are processed independently, even if the text is identical. Memory
reconciliation determines whether extracted procedures are new, duplicates, or supersede
existing memories. An empty source does not retire memories from another source.
`ingest_document(...)` is the blocking variant.
`schedule_document` runs on the current asyncio event loop, so the process must stay
alive; `engine.close()` waits for scheduled work to finish. The MCP `ingest_document` tool
and the demo console's upload both schedule in the background. On startup, pending
sources left pending by a previous process are resumed with `resume_pending_documents()`,
and sources left `processing` are marked `failed` so they can be retried.

Each processing run records stats on the source and returns them on
`DocumentIngestResult.stats`: chunks processed, procedures extracted, LLM calls, prompt /
completion / embedding / total tokens, embedding calls/texts, and duration. Processing has
a hard 1,000,000-token budget per source across LLM prompts, completions, and embedding
inputs. Configure it with `MARMA_DOCUMENT_TOKEN_LIMIT` (must be a positive integer).
The OpenAI provider uses response usage; providers without usage metadata are conservatively
estimated. Calls are rejected before dispatch when their estimated input plus bounded output
cannot fit in the remaining budget. Logs report per-chunk
progress and a final summary at `INFO`, and failures include partial usage. Custom LLM
providers must honor the `max_completion_tokens` argument and should report usage with
`marma.usage.record_llm_usage(...)`; custom embedders can report input usage with
`marma.usage.record_embedding_usage(...)`. The CLI prints the summary after
`marma docs add` and in `marma docs show`; the demo UI shows the same summary on each
processed document and toasts it when background processing finishes.

The local demo console (`make run-ui`) also includes a **Documents** tab for uploading
`.md`/`.markdown`/`.txt` files or pasting text, inspecting stored sources and their rules, and asking
citation-backed questions over uploaded documents.

## Using marma in your app

Create the engine once per process, and set `OPENAI_API_KEY` in the environment before the app starts.

### Async app (FastAPI, Starlette, aiohttp)

Await the engine methods directly in your handlers:

```python
# memory.py
from marma import create_engine

engine = create_engine()  # reads OPENAI_API_KEY and MARMA_* from the environment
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

### Sync app (Flask, Django, scripts)

Run one event loop in a background thread, and submit coroutines to it:

```python
# marma_client.py
import asyncio
import threading

from marma import Scope, create_engine, format_recall

engine = create_engine()

_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, daemon=True).start()


def _run(coro):
    return asyncio.run_coroutine_threadsafe(coro, _loop).result()


def recall_block(scope: Scope, query: str) -> str:
    return format_recall(_run(engine.recall(scope, query, limit=5)))


def remember(scope: Scope, text: str):
    return _run(engine.remember(scope, text))


def maintain(scope: Scope):
    return _run(engine.consolidate(scope)), _run(engine.prune(scope))
```

```python
# in a request handler
from flask import request
import marma_client as memory
from marma import Scope

@app.post("/chat")
def chat():
    scope = Scope(tenant_id="acme", user_id=request.headers["X-User-Id"], app_id="support-bot")
    message = request.json["message"]

    system_prompt = base_prompt + "\n\n" + memory.recall_block(scope, message)
    reply = call_llm(system_prompt, message)  # your LLM call

    # Only remember outcomes worth learning, not every message:
    # memory.remember(scope, "Refund approved after manager review.")
    return {"reply": reply}
```

Notes for sync apps:

- Don't use `--preload` with Gunicorn. The background thread must start in each worker, not before the fork.
- `remember` makes LLM calls and can take a second or more. If the request can't wait, move it to a background job.
- Run `maintain(scope)` on a schedule, such as a daily cron job.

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

## Scopes

Every read and write takes a `Scope(tenant_id, user_id, app_id, namespace)`. A memory is
only visible when all four fields match the scope that wrote it, so one database can serve
several apps, tenants, and users without mixing their memories.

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

For example, `acme/alice/support-bot` cannot see `acme/bob/support-bot` (different user),
`beta/alice/support-bot` (different tenant), or `acme/alice/marketing-bot` (different app).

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
pip install "marma[mcp] @ git+https://github.com/kharkar1148/marma.git@v0.1.0"
```

Point the host at an absolute `MARMA_DB_PATH` and a scope:

```jsonc
{
  "mcp": {
    "servers": {
      "marma": {
        "type": "local",
        "command": ["marma-mcp"],
        "environment": {
          "OPENAI_API_KEY": "{env:OPENAI_API_KEY}",
          "MARMA_DB_PATH": "/Users/you/.local/share/marma/memory.db",
          "MARMA_MCP_TENANT_ID": "you",
          "MARMA_MCP_APP_ID": "opencode"
        }
      }
    }
  }
}
```

The server exposes `recall`, `list_memories`, `advise`, `remember`, `store_memory`,
`ingest_event`, `ingest_document`, `list_documents`, `read_source`, `forget`,
`consolidate`, and `prune`. See [docs/mcp.md](docs/mcp.md) for the full tool reference
and host configs for OpenCode, Claude Desktop, and Cursor.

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
the demo UI with `make run-ui`.

### Releases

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


## License & Disclaimer

Distributed under the MIT License. See `LICENSE` for more information.

**Disclaimer:** This is an experimental, non-commercial open-source project provided free of charge ("as is"). In accordance with §§ 521, 523, 524 BGB, liability is limited to intent and gross negligence. Users configure their own third-party LLM API keys and manage their own local SQLite databases; the author(s) assume no responsibility for API costs, data loss, or outputs/advice generated by third-party language models.
