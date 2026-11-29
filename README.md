# marma

A framework-agnostic Python memory engine. `marma` turns app events and chat interactions into reusable procedural lessons (`trigger_condition -> lesson`), stores them in a single SQLite file, and recalls the relevant ones when a similar situation comes up.

## Install

```bash
poetry add marma
```

Requires Python 3.13+.

## Configure

`marma` reads its settings from environment variables. Only the API key is required.

| Variable | Purpose | Default |
| --- | --- | --- |
| `MARMA_LLM_API_KEY` | API key for extraction and reconciliation | falls back to `OPENAI_API_KEY` |
| `MARMA_LLM_MODEL` | Chat model | `gpt-4o-mini` |
| `MARMA_LLM_BASE_URL` | OpenAI-compatible endpoint (Ollama, Groq, OpenRouter, ...) | OpenAI |
| `MARMA_EMBEDDING_API_KEY` | API key for embeddings | falls back to `OPENAI_API_KEY` |
| `MARMA_EMBEDDING_MODEL` | Embedding model | `text-embedding-3-small` |
| `MARMA_EMBEDDING_BASE_URL` | OpenAI-compatible endpoint for embeddings | OpenAI |
| `MARMA_EMBEDDING_DIMENSIONS` | Embedding size, if the model supports choosing it | `1536` |
| `MARMA_DB_PATH` | SQLite database file | `marma.db` |

The database records the embedding model and dimensions when it is created. Opening it later with different values raises a `ConfigurationError`, so vectors from different models never mix. Use a new database path when you change embedding models.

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

    engine.close()


asyncio.run(main())
```

`format_recall` returns an empty string when nothing matches, so it's safe to append unconditionally. Pass `style="markdown"` for a Markdown block instead of XML.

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

Every read and write takes a `Scope(tenant_id, user_id, app_id, namespace)`. Memories are only visible to the exact scope that wrote them, so one database can serve several apps and tenants.

## Lifetimes

- When the LLM marks a lesson as temporary and sets `ttl_seconds`, it's stored as a short-term memory that expires after that many seconds.
- Lessons without a TTL are long-term and never expire on their own.

## Maintenance

Run these periodically (for example from a cron job):

```python
report = await engine.consolidate()  # expire, merge near-duplicates, decay stale rules
deleted = await engine.prune()  # remove old expired and superseded records
```

Both accept an optional `scope` to limit them to one scope.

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

## Development

```bash
poetry install
poetry run pytest
poetry run ruff check .
poetry run mypy
```
