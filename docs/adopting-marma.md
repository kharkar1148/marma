# Adopting marma in an existing system

This guide covers what a team needs to do to add `marma` to an existing application: setup, where to call it, and what to watch for in production.

## 1. Decide what the memories are for

Before writing code, answer three questions:

- **What situations should produce lessons?** Support tickets, deploy failures, user preferences, calendar events, chat turns, or uploaded SOPs and policies. Text, events, and documents become calls to `remember`, `ingest_event`, or `ingest_document`.
- **Where should advice be used?** Usually just before an LLM call, to add a recommendation or the recalled lessons to the system prompt.
- **Whose memories are these?** This decides your `Scope` (see section 4).

## 2. Install

`marma` is not on PyPI yet. Install it from a release tag or a local checkout:

```bash
# pip, pinned to a released git tag (recommended)
pip install "marma @ git+https://github.com/kharkar1148/marma.git@v0.1.1"

# or Poetry
poetry add "git+https://github.com/kharkar1148/marma.git@v0.1.1"

# or from a local checkout, in editable mode
pip install -e /path/to/marma
```

`marma` needs Python 3.13 or later. Its main dependencies are Pydantic, NumPy, the OpenAI SDK, SQLAlchemy, and aiosqlite.

## 3. Configure

Set these environment variables in your deployment (secrets manager, container env, or a `.env` file that is not committed). For local development, `make env` creates `envs/.env` from the bundled template; fill in `MARMA_API_KEY` and adjust the models if needed.

| Variable | Required | Notes |
| --- | --- | --- |
| `MARMA_PROVIDER` | No | `openai` (default) or `litellm`. Install the LiteLLM extra with `pip install 'marma[litellm]'` |
| `MARMA_API_KEY` | Yes for `openai` unless `MARMA_BASE_URL` is set | Used for both chat and embeddings. Optional for keyless local endpoints and for LiteLLM when provider-native keys are configured |
| `MARMA_BASE_URL` | No | OpenAI-compatible endpoint, LiteLLM proxy, or local server |
| `MARMA_LLM_MODEL` | No | Default `gpt-6-luna`. For `litellm`, use a provider prefix such as `ollama/llama3.1` |
| `MARMA_EMBEDDING_MODEL` | No | Default `text-embedding-3-small` |
| `MARMA_EMBEDDING_DIMENSIONS` | Required for `litellm` | Defaults to 1536 for `openai`. Must match the dimensions the embedding model returns |
| `MARMA_DOCUMENT_TOKEN_LIMIT` | No | Hard per-document token budget across LLM prompts, completions, and embedding inputs. Default `1000000` |
| `MARMA_DB_PATH` | No | Default `data/marma.db` under the working directory. Set an absolute path in production |

For a keyless local model with Ollama:

```bash
MARMA_PROVIDER=litellm
MARMA_LLM_MODEL=ollama/llama3.1
MARMA_EMBEDDING_MODEL=ollama/nomic-embed-text
MARMA_EMBEDDING_DIMENSIONS=768
```

One `MARMA_PROVIDER` and one `MARMA_BASE_URL` apply to both chat and embeddings, so both
go to the same endpoint. Separate providers for chat and embeddings are not currently
supported.

**Lock the embedding model early.** The database records the embedding model and dimensions when it is first created. Opening it later with a different model fails with a `ConfigurationError`. To change models, create a new database and re-ingest, or keep the old database until you have migrated.

## 4. Create the engine once

Create one engine when the application starts and reuse it for the life of the process.

```python
from marma import Scope, create_engine

engine = create_engine()  # reads MARMA_* environment variables
```

Pass explicit overrides when you need them, for example `create_engine(db_path="/var/lib/app/marma.db")`.

## 5. Choose scopes carefully

Every read and write takes a `Scope(tenant_id, user_id, app_id, namespace)`. Matching is exact:

- A memory is only visible to requests with the same scope.
- `None` matches only `None`. A record saved without a `user_id` will not appear for a request that has one.

Map these fields to your own identifiers and use the same mapping everywhere. A typical choice:

```python
scope = Scope(tenant_id=org.id, user_id=user.id, app_id="support-bot")
```

Use `user_id=None` for shared, team-wide lessons. Use `tenant_id` for hard isolation between customers.

## 6. Write memories

Call `remember` with plain text, or `ingest_event` with a structured event.

```python
from marma import EventPayload

await engine.remember(scope, "Refunds over $500 need manager approval.")

await engine.ingest_event(
    EventPayload(scope=scope, event_type="deploy_failed", data={"env": "staging", "exit_code": 1})
)
```

Each call sends the text to the LLM for extraction, and then for reconciliation when similar memories exist. Some useful patterns:

- Write memories **after** an outcome is known, such as after a ticket is resolved or a deploy fails, not on every message.
- Skip routine noise. Telemetry types like `heartbeat` and `ping` are ignored by default. Use `SalienceGate` to tune this.
- Call writes in the background when you can. They make LLM calls and take a second or more.

For explicit user requests that must never be dropped, use `store_memory`. It saves the text as a specific memory and can optionally propose a generic rule:

```python
await engine.store_memory(scope, "Use the staging cluster for load tests.", tags=["work"])
await engine.store_memory(scope, text, generalize=True)
```

## 7. Ingest document-backed procedures

For SOPs, policies, contracts, emails, and notes, use `ingest_document` (blocking) or `schedule_document` (background). Each upload is an independent source; marma does not compare versions or skip repeated content. It chunks the text, compiles cited procedures with an LLM, reconciles them into normal memories, and stores the source chunks so answers can cite them.

```python
from marma import DocumentKind

result = await engine.ingest_document(
    scope,
    title="Refund Policy",
    text=policy_text,
    document_key="refund-policy",
    kind=DocumentKind.POLICY,
)

# Or store the source immediately and process in the background:
scheduled = await engine.schedule_document(scope, title="Refund Policy", text=policy_text)
```

Use `schedule_document` for large uploads or request handlers. It returns `status="scheduled"`; poll `get_document()` or `list_documents()` until the document status is `ready` or `failed`. The process must stay alive while background work runs, and `engine.close()` waits for scheduled work to finish. On startup, call `resume_pending_documents()` to resume `pending` sources left by a previous process; interrupted `processing` sources are marked `failed` and can be re-uploaded.

Document processing uses a per-source token budget (`MARMA_DOCUMENT_TOKEN_LIMIT`, default 1,000,000) for extraction, embeddings, and reconciliation. Each source records chunks, procedures, provider calls, token usage, and duration.

The CLI and demo UI accept `.md`, `.markdown`, `.txt`, and `.pdf`. In Python, pass `pdf=pdf_bytes` in place of `text` to either document method. PDF text is extracted locally, and source chunks retain their original page numbers. Marma skips pages without embedded text and does not perform OCR. Upload unencrypted PDFs with embedded text.

PDF ingestion is supported on Linux and macOS. On Windows, install and run Marma inside Windows Subsystem for Linux (WSL), or upload the extracted text as a `.txt` file. Native Windows cannot run the current PDF worker because it relies on Unix resource limits.

Marma runs up to two PDF workers per process and asks callers to retry when both are busy. Each worker has a 10-second wall-clock deadline, an 8-second CPU limit, and bounded output. Linux enforces a 256 MiB address-space limit. macOS samples worker memory, so use macOS PDF ingestion for trusted files. Use Linux with a resource-limited deployment for untrusted PDFs.

Marma rejects PDFs larger than 10 MiB, longer than 50 pages, or containing more than 100,000 extracted characters. Before storing a PDF source or making a provider call, Marma sums the estimated extraction prompts and reserves up to 8,192 completion tokens per chunk. If the total exceeds `MARMA_DOCUMENT_TOKEN_LIMIT`, the upload is rejected. This is a conservative extraction estimate. During processing, the same budget also covers embedding and reconciliation calls, whose inputs depend on the extracted procedures. Export only the relevant pages to keep usage down. The budget applies to each file individually.

Pass one or more file paths explicitly to `marma docs add`.

```bash
marma docs add refund-policy.md --key refund-policy --kind policy --title "Refund Policy"
marma docs add handbook.pdf --kind policy
marma docs list
marma docs show <document_id>
marma docs remove <document_id>
```

## 8. Read memories before LLM calls

Call `recall` or `advise` before the LLM request, then add the result to your prompt.

```python
from marma import format_recall

hits = await engine.recall(scope, user_message, limit=5)
system_prompt = base_prompt + "\n\n" + format_recall(hits)
```

`format_recall` returns an empty string when nothing matches, so it's safe to append unconditionally. Hits from document-backed procedures include active evidence, and `format_recall` renders citations (document title, section, quote) in XML or Markdown. Use `await engine.read_source(scope, document_id, chunk_id)` to inspect a cited passage, or `list_documents` / `list_document_memories` for the source view.

If you want a synthesized recommendation rather than raw lessons:

```python
advice = await engine.advise(scope, situation, limit=5)  # None when nothing matches
```

For calendar or telemetry events, convert the event to text first with `event_to_text(event)`, then pass that text to `recall` or `advise`.

## 9. Schedule maintenance

Run maintenance periodically, for example once a day from a cron job or scheduler:

```python
await engine.consolidate()  # expires short-term memories, merges near-duplicates, decays stale lessons
await engine.prune()        # hard-deletes old expired, superseded, and retired records
```

Without this, short-term memories stay active after they expire in storage. Recall already ignores them, but the database keeps growing.

## 10. Connect marma to your framework

**Async frameworks (FastAPI, Starlette, aiohttp):** await the engine methods directly from your handlers.

**Synchronous frameworks (Flask, Django without async views):** run one event loop in a background thread and submit coroutines to it:

```python
import asyncio
import threading

_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, daemon=True).start()

def run(coro):
    return asyncio.run_coroutine_threadsafe(coro, _loop).result()

result = run(engine.recall(scope, query))
```

Create the engine after the process has started, not before a fork. With Gunicorn, avoid `--preload` for this reason.

If your agent host supports the Model Context Protocol, you can skip custom integration and run the bundled `marma-mcp` server instead. It exposes recall, advice, writes, document ingestion, and maintenance for one configured scope. See [mcp.md](mcp.md).

## 11. Shut down cleanly

Close the engine when the process stops:

```python
await engine.close()
```

## 12. Plan for data and privacy

- **Data leaves your infrastructure.** Remembered text, events, ingested documents, and recall/advice queries are sent to the configured LLM and embedding provider. If you route through a proxy or LiteLLM, that service may forward requests to another provider. Before sending data, review the provider's data retention and processing terms, and check whether your deployment has consent, contractual, or regulatory requirements (for example around data residency, retention, or sensitive information). Avoid writing secrets, credentials, or personal data you can't send to a third party.
- **The database is plaintext.** SQLite files are not encrypted. Use filesystem permissions and encrypted disks, and keep backups under the same controls as your other user data.
- **Back up the database file.** Stop writes or use SQLite's backup API for a consistent copy.
- **Deleting user data requires explicit IDs.** marma has no delete-by-scope API. List the records in the scope, then pass the IDs you own to `await engine.forget(scope, record_ids)`. Use `forget_document(scope, document_id)` to remove a document source and any memories left without active evidence. `prune` only removes old expired, superseded, and retired records, so plan explicit deletion if you need it for compliance.

## 13. Test it before rolling out

- Run `remember` and `recall` against a temporary database (`db_path` pointing at a temp file) in your test suite. Don't point tests at production data.
- Use `llm=` and `embedder=` overrides in tests, so the suite doesn't call paid APIs. `marma`'s own test suite shows the pattern.
- Start in shadow mode: write memories and log what `recall` would have returned, without changing the prompt, until the results look right.

## 14. Operational checklist

- [ ] Environment variables set, with the embedding model chosen and documented
- [ ] Absolute `MARMA_DB_PATH` on a persistent volume
- [ ] Engine created once per process and closed on shutdown
- [ ] Scope mapping documented and used consistently
- [ ] Writes triggered by outcomes, not every message
- [ ] Document sources ingested through `ingest_document` / `schedule_document` or the CLI, with citations verified
- [ ] `recall` or `advise` added to prompts, behind a feature flag
- [ ] Daily `consolidate` and `prune` scheduled
- [ ] Backups in place, and privacy review done for what gets sent to providers
- [ ] Tests use a temporary database and fake providers
