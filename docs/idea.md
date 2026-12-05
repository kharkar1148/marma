# Project Plan: `marma`

## 1. Project Scope & Core Goal
**`marma`** (`import marma`) is an open-source, framework-agnostic Python memory engine that ingests any text or event (chat messages, app events, documents, notes, or anything else describable), distills them into durable **procedural wisdom** (`trigger_condition -> lesson` rules), and retrieves relevant lessons when matching situations occur.

* **Core Differentiator:** Event-driven procedural wisdom with explicit `short_term` vs. `long_term` horizons, TTL expiration, and state reconciliation (`ADD` / `UPDATE` / `SUPERSEDE` / `NOOP`)—embeddable in a single SQLite file with zero external servers.
* **Tech Stack:**
  * **Core:** Python 3.10+, Pydantic v2, NumPy (exact vector similarity in Python), SQLite (`sqlite3` + FTS5 lexical search).
  * **Providers (MVP):** Official `openai` SDK (`AsyncOpenAI`) behind strict `LLMProvider` and `EmbeddingProvider` protocols (automatically supports OpenAI-compatible endpoints like Ollama, Groq, and OpenRouter via `base_url`), structured so `LiteLLMProvider` can be added later as a drop-in adapter without touching core engine code.
  * **Surfaces:** Python SDK (`MarmaEngine`), optional `mcp` server, and optional FastAPI wrapper.
* **Design Constraints:**
  * Framework-agnostic (no LangChain/LlamaIndex lock-in; `MarmaEngine` never imports `openai` directly).
  * Keep extraction Pydantic schemas flat and standard so `response_model` works identically across `OpenAIProvider` and future `LiteLLMProvider`.
  * Async-first core API (`MarmaEngine`) with clean multi-app scoping (`tenant_id`, `user_id`, `app_id`, `namespace`).

---

## 2. Implementation Roadmap & To-Dos

### Phase 1: Package Scaffold, Contracts & OpenAI Adapter
* [ ] Initialize `marma/` package layout and `pyproject.toml` (Hatchling build, Ruff, Mypy strict, Pytest; `pydantic`, `numpy`, `openai` in dependencies).
* [ ] Implement `marma/models.py`:
  * `Scope` (multi-tenant/multi-app filtering).
  * `EventPayload` (incoming structured events from apps/agents).
  * `Horizon` (`short_term` | `long_term`) & `MemoryStatus` (`active` | `superseded` | `expired`).
  * `WisdomRecord`, `WisdomCandidate`, and `RecallHit`.
* [ ] Implement `marma/protocols.py`:
  * `MemoryStore`, `LLMProvider` (`extract(..., response_model)`), and `EmbeddingProvider` (`dimensions`, `embed(texts)`).
* [ ] Implement `marma/providers/openai.py`:
  * `OpenAIProvider` wrapping `AsyncOpenAI` (`chat.completions.parse` for structured extraction + `embeddings.create` for vectors), supporting configurable `base_url`, `chat_model`, `embedding_model`, and `dimensions`.
* [ ] Implement `marma/stores/memory.py`:
  * `InMemoryStore` using NumPy cosine similarity + token/substring matching for zero-dep unit testing.

### Phase 2: Write Pipeline & Reconciliation Engine
* [ ] Implement `marma/reconciliation.py`:
  * Salience gatekeeper (filter out low-signal routine events before LLM calls).
  * LLM extraction prompt + structured output parsing into flat `WisdomCandidate` schemas.
  * State reconciliation logic: compare candidates against existing similar records to execute `ADD`, `UPDATE`, `SUPERSEDE`, or `NOOP`.
* [ ] Implement `marma/engine.py` (`MarmaEngine.ingest_event()` and `MarmaEngine.remember()`).

### Phase 3: Read Pipeline & Hybrid Ranking
* [ ] Implement `marma/ranking.py`:
  * Reciprocal Rank Fusion (RRF) combining NumPy vector similarity (on `trigger_condition`) and FTS5/lexical search.
  * Composite scoring weighting semantic relevance, `salience`, recency decay, and `reinforcement_count`.
* [ ] Implement `MarmaEngine.recall()` and `marma/formatting.py` (clean XML/Markdown context block formatter for LLM system prompts).

### Phase 4: Persistent SQLite Store & Sleep Cycle
* [ ] Implement `marma/stores/sqlite.py`:
  * WAL-mode SQLite schema with FTS5 virtual table for lexical retrieval and serialized float32 embeddings scored in Python via NumPy.
* [ ] Implement `MarmaEngine.consolidate()` / `prune()`:
  * Expire `short_term` records past `expires_at`, decay stale unreinforced rules, and merge near-duplicates.

### Phase 5: Surfaces, Provider Expansion & Developer Experience
* [ ] Add unit & integration test suite (`tests/`) with mock `LLMProvider`/`EmbeddingProvider` fixtures covering reconciliation transitions, TTL expiration, scope isolation, and SQLite persistence.
* [ ] Add optional `marma.mcp` server exposing `ingest_event`, `remember`, and `recall` tools.
* [ ] Add minimal FastAPI wrapper example and `README.md` quickstart.
* [ ] *(Post-MVP)* Add `marma/providers/litellm.py` (`LiteLLMProvider`) as an optional extra (`marma[litellm]`) implementing `LLMProvider` and `EmbeddingProvider`.