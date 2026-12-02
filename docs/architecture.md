# marma architecture

This document describes how `marma` is put together. Diagrams use [Mermaid](https://mermaid.js.org/), which GitHub renders directly.

## 1. System context

Where `marma` sits relative to the application and external services.

```mermaid
flowchart LR
    App["Application or agent"]
    Caller["Your code<br/>create_engine() + engine methods"]
    subgraph marma["marma (in-process library)"]
        Engine["MarmaEngine"]
    end
    LLM["LLM endpoint<br/>OpenAI or compatible"]
    Embed["Embedding endpoint<br/>OpenAI or compatible"]
    DB[("SQLite file<br/>MARMA_DB_PATH")]

    App --> Caller --> Engine
    Engine -- "extract / decide actions" --> LLM
    Engine -- "embed text" --> Embed
    Engine -- "read / write memories" --> DB
```

`marma` is a library, not a service. Everything runs in the caller's process, and the only network calls go to the configured LLM and embedding endpoints.

## 2. Module structure

Dependencies point downward. The engine depends only on protocols, so it never imports `openai` or `sqlite3` directly.

```mermaid
flowchart TD
    Factory["factory.py<br/>create_engine()"]
    Engine["engine.py<br/>MarmaEngine"]
    Salience["salience.py<br/>SalienceGate, event_to_text"]
    Reconcile["reconciliation.py<br/>extraction and decision prompts"]
    Ranking["ranking.py<br/>RRF and composite score"]
    Maint["maintenance.py<br/>consolidate, prune"]
    Format["formatting.py<br/>format_recall"]
    Protocols["protocols.py<br/>MemoryStore, LLMProvider, EmbeddingProvider"]
    Models["models.py<br/>Scope, WisdomRecord, RecallHit, ..."]
    Vectors["vectors.py<br/>cosine_similarities"]
    Settings["settings.py<br/>MarmaSettings (MARMA_*)"]
    Providers["providers/<br/>OpenAI adapters"]
    Stores["stores/<br/>SQLiteStore, InMemoryStore"]

    Factory --> Settings
    Factory --> Providers
    Factory --> Stores
    Factory --> Engine

    Engine --> Salience
    Engine --> Reconcile
    Engine --> Ranking
    Engine --> Maint
    Engine --> Protocols
    Engine --> Models
    Engine --> Vectors

    Format --> Models
    Ranking --> Models
    Maint --> Protocols
    Maint --> Vectors
    Reconcile --> Protocols
    Reconcile --> Models
    Salience --> Models
    Providers --> Protocols
    Providers --> Settings
    Stores --> Protocols
    Stores --> Models
    Stores --> Vectors
```

## 3. Write path: `remember()` and `ingest_event()`

Both entry points share the same pipeline. `ingest_event()` first turns the event into text.

```mermaid
flowchart TD
    Start(["remember(scope, text)<br/>or ingest_event(event)"]) --> IsEvent{"Event input?"}
    IsEvent -- yes --> Ignored{"Ignored event type<br/>or too short?"}
    IsEvent -- no --> ShortText{"Text too short?"}
    Ignored -- yes --> Skip1(["skipped: salience"])
    Ignored -- no --> ToText["event_to_text()"]
    ShortText -- yes --> Skip1
    ShortText -- no --> Extract
    ToText --> Extract

    Extract["LLM extraction<br/>extract_candidates()"] --> Gate{"Any candidate with<br/>salience ≥ 0.3?"}
    Gate -- no --> Skip2(["skipped: no_candidates"])
    Gate -- yes --> Embed["Embed each candidate's<br/>trigger_condition (one batch)"]

    Embed --> Neighbors["For each candidate: top-k vector search<br/>keep similarity ≥ 0.4, drop expired"]
    Neighbors --> HasNeighbors{"Any candidate<br/>has neighbors?"}
    HasNeighbors -- no --> AddAll["Every candidate → ADD"]
    HasNeighbors -- yes --> Decide["LLM decision call<br/>decide_actions()"]
    Decide --> Validate["validate_decision()<br/>missing or unknown target → ADD"]

    Validate --> Apply{"Action"}
    AddAll --> Apply
    Apply -- ADD --> DoAdd["Insert new record<br/>+ embedding"]
    Apply -- UPDATE --> DoUpdate["Rewrite trigger and lesson,<br/>re-embed, reinforce"]
    Apply -- SUPERSEDE --> DoSupersede["Insert new record,<br/>retire old one"]
    Apply -- NOOP --> DoNoop["Reinforce matched record,<br/>content unchanged"]

    DoAdd --> Result(["IngestResult"])
    DoUpdate --> Result
    DoSupersede --> Result
    DoNoop --> Result
```

### Sequence for one `remember()` call with an existing similar memory

```mermaid
sequenceDiagram
    autonumber
    participant C as Caller
    participant E as MarmaEngine
    participant L as LLMProvider
    participant M as EmbeddingProvider
    participant S as MemoryStore

    C->>E: remember(scope, text)
    E->>E: SalienceGate.allows_text()
    E->>L: extract(messages, ExtractionResult)
    L-->>E: candidates
    E->>E: drop candidates with salience < 0.3
    E->>M: embed([trigger_condition, ...])
    M-->>E: vectors
    loop each candidate
        E->>S: vector_search(scope, vector, top_k)
        S-->>E: hits with similarity
        E->>E: keep similarity ≥ 0.4, drop expired
    end
    E->>L: extract(messages, ReconciliationPlan)
    L-->>E: decisions
    E->>E: validate_decision() per candidate
    E->>S: add / update / get + update
    S-->>E: ok
    E-->>C: IngestResult
```

## 4. Reconciliation rules

How each action changes stored state.

| Action | Stored effect | Reinforcement | Notes |
| --- | --- | --- | --- |
| `ADD` | New `active` record with embedding | none | TTL sets `short_term` and `expires_at`; otherwise `long_term` |
| `UPDATE` | Target keeps its ID; trigger, lesson, and embedding are replaced | `+1` count, `last_reinforced_at` set | Salience becomes the max of old and new |
| `SUPERSEDE` | New record added; target set to `superseded` with `superseded_by` | none on target | Old record stays in the store until pruned |
| `NOOP` | Target content unchanged | `+1` count, `last_reinforced_at` set | Repeat observation counts as reinforcement |

## 5. Read path: `recall()`

```mermaid
flowchart TD
    Q(["recall(scope, query, limit)"]) --> Blank{"Blank query<br/>or limit ≤ 0?"}
    Blank -- yes --> Empty(["[]"])
    Blank -- no --> EmbedQ["Embed query"]
    EmbedQ --> Vec["Vector search<br/>pool = max(4 × limit, 20)"]
    EmbedQ --> Lex["Full-text search<br/>same pool size"]
    Vec --> Live["Drop expired records"]
    Lex --> Live
    Live --> RRF["Reciprocal rank fusion<br/>score = Σ 1 / (60 + rank)"]
    RRF --> Score["Composite score per record:<br/>0.5 relevance + 0.2 salience<br/>+ 0.2 recency + 0.1 reinforcement"]
    Score --> Top["Sort, keep top limit"]
    Top --> Label["Label source:<br/>vector, lexical, or hybrid"]
    Label --> Out(["list of RecallHit"])
```

Recency halves every 30 days, measured from the last reinforcement (or creation if never reinforced). Reinforcement scores `n / (n + 1)`, so it saturates.

`format_recall()` turns the hits into an XML or Markdown block for a system prompt. It returns an empty string when there are no hits.

## 6. Maintenance

`consolidate()` and `prune()` are meant to run periodically, for example from a cron job.

```mermaid
flowchart TD
    subgraph consolidate["consolidate with optional scope"]
        C1["Scan active records"] --> C2{"expires_at ≤ now?"}
        C2 -- yes --> C3["Mark expired"]
        C2 -- no --> C4["Keep as live"]
        C4 --> C5["Merge near-duplicates<br/>same horizon, cosine ≥ 0.92<br/>stronger record survives"]
        C5 --> C6["Duplicates → superseded<br/>survivor gets summed reinforcement,<br/>max salience, later expiry"]
        C6 --> C7{"Unreinforced and<br/>older than 60 days?"}
        C7 -- yes --> C8["salience × 0.9"]
        C7 -- no --> C9["Unchanged"]
    end

    subgraph prune["prune with optional scope"]
        P1["Scan expired and superseded"] --> P2{"updated_at older<br/>than 30 days?"}
        P2 -- yes --> P3["Hard delete"]
        P2 -- no --> P4["Keep"]
    end
```

## 7. Data model

```mermaid
classDiagram
    class Scope {
        +str tenant_id
        +str user_id
        +str app_id
        +str namespace
    }
    class WisdomRecord {
        +str id
        +str trigger_condition
        +str lesson
        +float salience
        +Horizon horizon
        +MemoryStatus status
        +int reinforcement_count
        +datetime created_at
        +datetime updated_at
        +datetime last_reinforced_at
        +datetime expires_at
        +str superseded_by
    }
    class WisdomCandidate {
        +str trigger_condition
        +str lesson
        +float salience
        +Horizon horizon
        +int ttl_seconds
    }
    class EventPayload {
        +str event_type
        +dict data
        +datetime occurred_at
    }
    class RecallHit {
        +float score
        +str source
    }
    class Horizon {
        <<enumeration>>
        short_term
        long_term
    }
    class MemoryStatus {
        <<enumeration>>
        active
        superseded
        expired
    }

    WisdomRecord --> Scope
    WisdomRecord --> Horizon
    WisdomRecord --> MemoryStatus
    EventPayload --> Scope
    RecallHit --> WisdomRecord
    WisdomCandidate ..> WisdomRecord : becomes on ADD
```

## 8. Record lifecycle

```mermaid
stateDiagram-v2
    [*] --> active: ADD or merge survivor
    active --> active: UPDATE, NOOP, decay (reinforce or lower salience)
    active --> superseded: SUPERSEDE or near-duplicate merge
    active --> expired: expires_at passes (consolidate)
    superseded --> [*]: prune after 30 days
    expired --> [*]: prune after 30 days
```

Expired records that haven't been consolidated yet are still `active` in storage, but `recall()` and reconciliation already ignore them because they check `expires_at` at read time.

## 9. SQLite storage

Tables and indexes created by Alembic migrations packaged with Marma. Pending migrations run when `SQLiteStore` opens the database. The database runs in WAL mode.

```mermaid
erDiagram
    META {
        text key PK
        text value
    }
    MEMORIES {
        text id PK
        text tenant_id
        text user_id
        text app_id
        text namespace
        text trigger_condition
        text lesson
        real salience
        text horizon
        text status
        integer reinforcement_count
        text created_at
        text updated_at
        text last_reinforced_at
        text expires_at
        text superseded_by
        blob embedding
    }
    MEMORIES_FTS {
        text id UNINDEXED
        text text "porter unicode61 tokenizer"
    }

    MEMORIES ||--|| MEMORIES_FTS : "indexed by id"
```

- `META` stores `embedding_model` and `dimensions`. Opening the database with different values raises an error.
- `idx_memories_scope` covers `(tenant_id, namespace, app_id, user_id, status)` for scope-filtered queries.
- `embedding` is a float32 array stored as bytes.
- Vector search loads active embeddings for the scope and scores them with NumPy. There is no vector index.

## 10. Runtime configuration

```mermaid
flowchart LR
    Env["Environment<br/>MARMA_*, OPENAI_API_KEY"] --> Settings["MarmaSettings"]
    Overrides["create_engine() arguments<br/>db_path, llm, embedder, configs"] --> Factory["create_engine()"]
    Settings --> Factory
    Factory --> Engine["MarmaEngine"]
    Factory --> Store["SQLiteStore(db_path)"]
    Factory --> LLM["OpenAILLMProvider<br/>or custom LLMProvider"]
    Factory --> Emb["OpenAIEmbeddingProvider<br/>or custom EmbeddingProvider"]
```

Constructor arguments take precedence over environment variables. Missing API keys raise a `ConfigurationError` that names the variable to set.
