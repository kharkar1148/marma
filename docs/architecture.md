# marma architecture

This document describes how `marma` is put together. Diagrams use [Mermaid](https://mermaid.js.org/), which GitHub renders directly.

## 1. System context

Where `marma` sits relative to the application, the bundled interfaces, and external services.

```mermaid
flowchart LR
    App["Application or agent"]
    Caller["Your code<br/>create_engine() + engine methods"]
    MCPHost["MCP host"]
    CLI["marma CLI"]

    subgraph marma["marma (in-process library + local interfaces)"]
        Engine["MarmaEngine"]
        MCP["marma-mcp<br/>one scope per process"]
        Documents["Document pipeline"]
        Engine --- Documents
        MCP --> Engine
        CLI --> Engine
    end

    Files["Markdown, text, and PDF files"]
    PDFWorker["Local PDF extraction subprocess"]
    LLM["LLM endpoint<br/>OpenAI or compatible"]
    Embed["Embedding endpoint<br/>OpenAI or compatible"]
    DB[("SQLite file<br/>MARMA_DB_PATH")]

    App --> Caller --> Engine
    MCPHost --> MCP
    Files --> CLI
    Documents -- "PDF bytes" --> PDFWorker
    PDFWorker -- "text per page" --> Documents
    Engine -- "extract / reconcile / advise" --> LLM
    Engine -- "embed triggers and queries" --> Embed
    Engine -- "memories, documents, chunks, evidence" --> DB
```

The Marma library runs in the caller's process. The optional MCP server and CLI run locally in separate processes. The document pipeline starts a local subprocess to extract PDF text. During ingestion, Marma stages the document before calling the configured LLM and embedding endpoints. The default SQLite store retains the document chunks and the evidence attached to compiled memories.

## 2. Module structure

`engine.py` depends on protocols and internal modules, never directly on `openai` or `sqlite3`. Provider and store implementations are wired by `factory.py`.

```mermaid
flowchart TD
    CLI["cli.py<br/>marma CLI"]
    MCP["mcp/server.py<br/>MCP tools"]
    Factory["factory.py<br/>create_engine()"]
    Engine["engine.py<br/>MarmaEngine"]
    DocumentFiles["document_files.py<br/>file input and PDF worker management"]
    PDFWorker["_pdf_worker.py<br/>local subprocess using pypdf"]
    Documents["documents.py<br/>chunk_text, compile_chunk"]
    Salience["salience.py<br/>SalienceGate, event_to_text"]
    Reconcile["reconciliation.py<br/>extract and decide prompts"]
    Synthesis["synthesis.py<br/>advise() recommendation"]
    Ranking["ranking.py<br/>RRF and composite score"]
    Maint["maintenance.py<br/>consolidate, prune"]
    Format["formatting.py<br/>format_recall"]
    Tags["tags.py<br/>ALLOWED_TAGS"]
    Budget["token_budget.py<br/>prompt/embedding reserves"]
    Usage["usage.py<br/>per-call usage sink"]
    Protocols["protocols.py<br/>MemoryStore, TransactionalDocumentStore,<br/>LLMProvider, EmbeddingProvider"]
    Models["models.py<br/>Scope, WisdomRecord, documents, evidence"]
    Errors["errors.py<br/>ConfigurationError, token limit"]
    Vectors["vectors.py<br/>cosine_similarities"]
    Settings["settings.py<br/>MarmaSettings (MARMA_*)"]
    Providers["providers/<br/>OpenAI, LiteLLM adapters"]
    Stores["stores/<br/>SQLiteStore, InMemoryStore"]
    ORM["stores/orm.py<br/>SQLAlchemy ORM mappings"]
    Migrations["stores/migrations/<br/>Alembic revisions + runner"]

    CLI --> Engine
    CLI --> DocumentFiles
    CLI --> Factory
    MCP --> Engine
    MCP --> Factory
    MCP --> Format
    Factory --> Settings
    Factory --> Providers
    Factory --> Stores
    Factory --> Engine

    Engine --> Documents
    Engine --> DocumentFiles
    Engine --> Salience
    Engine --> Reconcile
    Engine --> Synthesis
    Engine --> Ranking
    Engine --> Maint
    Engine --> Tags
    Engine --> Budget
    Engine --> Usage

    Engine --> Protocols
    Engine --> Models
    Engine --> Errors

    DocumentFiles -- "starts subprocess for PDFs" --> PDFWorker
    DocumentFiles --> Documents
    Documents --> Protocols
    Documents --> Models
    Synthesis --> Protocols
    Synthesis --> Models
    Format --> Models
    Ranking --> Models
    Maint --> Protocols
    Maint --> Vectors
    Maint --> Models
    Reconcile --> Protocols
    Reconcile --> Models
    Salience --> Models
    Protocols --> Models

    Providers --> Protocols
    Providers --> Settings
    Providers --> Usage
    Stores --> Protocols
    Stores --> Models
    Stores --> ORM
    Stores --> Migrations
    Stores --> Vectors
```

`InMemoryStore` implements both `MemoryStore` and `DocumentStore` and is used by tests and offline tooling. `SQLiteStore` is the production store.

## 3. Write path: `remember()` and `ingest_event()`

Both entry points share the same pipeline. `ingest_event()` first checks the event salience gate and turns the event into text.

```mermaid
flowchart TD
    Start(["remember(scope, text)<br/>or ingest_event(event)"]) --> IsEvent{"Event input?"}
    IsEvent -- yes --> Ignored{"Ignored event type?"}
    Ignored -- yes --> Skip0(["skipped: salience"])
    Ignored -- no --> ToText["event_to_text()"]
    IsEvent -- no --> ShortText{"Text shorter than<br/>min_text_length?"}
    ShortText -- yes --> Skip1(["skipped: salience"])
    ShortText -- no --> Extract
    ToText --> Extract

    Extract["One LLM extraction call<br/>specific + anchors + optional generic"] --> Gate{"Any candidate<br/>salience ≥ 0.3?"}
    Gate -- no --> Skip2(["skipped: no_candidates"])
    Gate -- yes --> Embed["Embed every candidate trigger<br/>(specific and generic, one batch)"]

    Embed --> Neighbors["For each candidate: exact-scope top-k<br/>same abstraction level, similarity ≥ 0.4"]
    Neighbors --> HasNeighbors{"Any candidate<br/>has neighbors?"}
    HasNeighbors -- no --> AddAll["Every candidate → ADD"]
    HasNeighbors -- yes --> Decide["One batched LLM decision call<br/>decide_actions()"]
    Decide --> Validate["validate_decision()<br/>missing or unknown target → ADD"]

    Validate --> ApplySpecific["Apply specific candidates first<br/>resolve their stored memory IDs"]
    AddAll --> ApplySpecific
    ApplySpecific --> ApplyGeneric["Apply generic candidates second;<br/>link each with supported_by → specific ID"]
    ApplyGeneric --> Apply{"Action"}
    Apply -- ADD --> DoAdd["Insert new record<br/>+ embedding"]
    Apply -- UPDATE --> DoUpdate["Refine same-level memory,<br/>merge links, re-embed, reinforce"]
    Apply -- SUPERSEDE --> DoSupersede["Insert replacement;<br/>add superseded_by link"]
    Apply -- NOOP --> DoNoop["Reinforce matched record;<br/>merge support link"]

    DoAdd --> Evidence
    DoUpdate --> Evidence
    DoSupersede --> Evidence
    DoNoop --> Evidence
    Evidence["Attach MemoryEvidence<br/>(origin: experience or event)"] --> Result(["IngestResult"])
```

The extraction prompt preserves named entities in `specific` and asks for up to three source-checked `specific_anchors`. `_preserve_specific_anchors()` enforces those anchors in the specific trigger and lesson. Generic candidates describe a bounded reusable rule and keep preconditions. `ingest_event()` events with a title, description, or data pass the event gate; otherwise the rendered text must meet the minimum length. Default ignored event types are `heartbeat`, `ping`, `poll`, and `page_view`.

### Sequence for one `remember()` call with an existing similar memory

```mermaid
sequenceDiagram
    autonumber
    participant C as Caller
    participant E as MarmaEngine
    participant L as LLMProvider
    participant M as EmbeddingProvider
    participant S as MemoryStore
    participant D as DocumentStore

    C->>E: remember(scope, text)
    E->>E: SalienceGate.allows_text()
    E->>L: extract(messages, ExtractionResult)
    L-->>E: specific candidates + anchors + optional generic
    E->>E: enforce anchors and drop salience < 0.3
    E->>M: embed([trigger_condition, ...])
    M-->>E: vectors
    loop each candidate at its abstraction level
        E->>S: vector_search(scope, vector, top_k, level)
        S-->>E: hits with similarity
        E->>E: keep similarity ≥ 0.4, drop expired
    end
    E->>L: one batched extract(messages, ReconciliationPlan)
    L-->>E: decisions
    E->>E: validate_decision() per candidate
    E->>S: apply specifics and resolve IDs
    E->>S: apply generic rules with supported_by links
    E->>D: attach_evidence() for each written memory
    S-->>E: ok
    E-->>C: IngestResult
```

`store_memory()` is an explicit one-record save that is never dropped. The LLM enriches trigger, lesson, and allowed tags; if enrichment fails, the text is stored as written. With `generalize=True`, the same enrichment call may also return a bounded generic candidate. The specific record is inserted directly at level `0`; the generic one goes through same-scope, level-1 reconciliation and links back with `supported_by`. Explicit writes also attach `MemoryEvidence` with `origin_kind="manual"`.

`import_memories()` is a bulk seeding path: it embeds pre-written `(trigger, lesson)` pairs and inserts specific long-term memories directly without an LLM extraction call.

### Document write path

Each upload is an independent document source: marma does not compare versions, skip repeated content, or retire memories from another source when a document is empty.

```mermaid
flowchart TD
    Start(["ingest_document() or schedule_document()"]) --> Input{"Input type"}
    Input -- "Markdown or plain text" --> Normalize["Normalize and validate text in-process"]
    Normalize --> TextChunk["Chunk text using Markdown headings when present"]
    Input -- "PDF bytes" --> CheckPDF["Validate PDF bytes and acquire worker slot"]
    CheckPDF --> ExtractPDF["Separate subprocess extracts text per page<br/>10-second deadline, 2 workers per process"]
    ExtractPDF --> PDFChunk["Chunk text in-process by original page number"]
    PDFChunk --> Preflight["Check PDF extraction token reserve"]
    TextChunk --> Store["Store DocumentSource (pending)<br/>+ DocumentChunk rows"]
    Preflight --> Store
    Store --> Blocking{"Blocking?"}
    Blocking -- "ingest_document" --> Process["_process_document()<br/>status: processing"]
    Blocking -- "schedule_document" --> Bg["Return scheduled;<br/>process in background<br/>max 10 concurrent documents"]
    Bg --> Process

    Process --> PerChunk["For each chunk: compile_chunk()<br/>LLM extracts cited procedures;<br/>reject quotes not in chunk; dedupe"]
    PerChunk --> Procedures{"Any procedures?"}
    Procedures -- no --> ReadyEmpty["status: ready<br/>result: empty"]
    Procedures -- yes --> EmbedProc["Embed trigger_condition for all procedures<br/>enforce per-document token budget"]
    EmbedProc --> Neighbor["For each procedure: same-scope<br/>level-0 neighbor search"]
    Neighbor --> Decisions["Batched decide_actions()<br/>for procedures with neighbors (50 per batch)"]
    Decisions --> Apply["Begin transaction and check source status<br/>Apply decisions in order"]
    Apply --> Attach["Attach MemoryEvidence per memory<br/>source IDs, quote, section, PDF page if present"]
    Attach --> Ready["Set status to ready and commit transaction<br/>DocumentIngestResult"]
```

Document processing details:

- Limits: `MAX_DOCUMENT_CHARS = 2,000,000`, `MAX_DOCUMENT_CHUNKS = 500`, `MAX_CANDIDATES_PER_CHUNK = 10`.
- PDF uploads are capped at 10 MiB, 50 pages, and 100,000 extracted characters. A bounded subprocess extracts the text before staging. The engine chunks embedded text per page, uses the stored page number for citations, and checks extraction reserves against the document budget before writing the source or calling any provider.
- The compiler prompt asks for actionable procedures only, verbatim quotes, and tags from the allowed list. Candidates whose quote is not present in the chunk are dropped. Procedures are deduped by `rule_key` or by trigger/lesson casefold.
- Document procedures are embedded in one batch. `_MeteredLLM` reserves prompt bytes plus completion tokens before each call and rejects work that would exceed the per-document token budget (default 1,000,000). Providers without usage metadata are conservatively estimated.
- During document reconciliation, `UPDATE` is coerced to `SUPERSEDE` so a new source creates replacement rules rather than silently rewriting an existing memory. `NOOP` attaches legacy evidence only if the matched memory has no evidence yet.
- `schedule_document()` returns status `scheduled` immediately after storing source and chunks. Poll `get_document()` / `list_documents()` for document status: `pending` → `processing` → `ready` or `failed`. On restart, `resume_pending_documents()` resumes `pending` sources and marks interrupted `processing` sources as `failed`.
- Publishing commits all memory changes, evidence, and the `ready` status together. A failed write rolls back the full set of changes. Provider calls finish before the transaction begins.
- `forget_document()` cancels local in-flight processing. It removes the document, chunks, evidence, and memories without other active evidence in one transaction. Publishing checks the source status inside its transaction so it cannot publish a deleted source.

## 4. Reconciliation rules

How each action changes stored state.

| Action | Stored effect | Reinforcement | Notes |
| --- | --- | --- | --- |
| `ADD` | New `active` record with embedding | none | `ttl_seconds` sets `short_term` and `expires_at`; otherwise `long_term` |
| `UPDATE` | Same-level target keeps its ID; trigger, lesson, and embedding are refined; links are unioned; `rule_key` is filled if missing | `+1` count, `last_reinforced_at` set | Salience becomes the max of old and new; coerced to `SUPERSEDE` in document processing |
| `SUPERSEDE` | New same-level record added; target set to `superseded` with a `superseded_by` link | none on target | Old record stays in the store until pruned |
| `NOOP` | Target content unchanged; incoming support links are still unioned; `rule_key` is filled if missing | `+1` count, `last_reinforced_at` set | Repeat observation counts as reinforcement |

Links use two types: `superseded_by` points from a retired memory to its replacement, and `supported_by` points from a generic memory to the specific memory supporting it.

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
    Live --> RRF["Reciprocal rank fusion<br/>raw = Σ 1 / (60 + rank)"]
    RRF --> Normalize["Normalize relevance by peak RRF score"]
    Normalize --> Score["Composite score per record:<br/>0.5 relevance + 0.2 salience<br/>+ 0.2 recency + 0.1 reinforcement"]
    Score --> Specificity["Slight 0.93 multiplier<br/>for generic memories"]
    Specificity --> Top["Sort, keep top limit"]
    Top --> Evidence["Load active MemoryEvidence<br/>for returned memories"]
    Evidence --> Label["Label source:<br/>vector, lexical, or hybrid"]
    Label --> Out(["list of RecallHit"])
```

Recency halves every 30 days, measured from the last reinforcement (or creation if never reinforced). Reinforcement scores `n / (n + 1)`, so it saturates.

`format_recall()` turns hits into an XML or Markdown block for a system prompt and returns an empty string when there are no hits. Only active evidence with `origin_kind="document"` is rendered, as `<source ...>` attributes or Markdown citations with title and section. The MCP `recall` tool returns both the formatted `context` and structured hits including evidence. `advise()` recalls hits (unless supplied), asks the LLM for a recommendation with steps and used memory IDs, and filters `memory_ids` to the recalled set.

## 6. Maintenance

`consolidate()` and `prune()` accept an optional scope and are meant to run periodically, for example from a cron job.

```mermaid
flowchart TD
    subgraph consolidate["consolidate with optional scope"]
        C1["Scan active records"] --> C2{"expires_at ≤ now?"}
        C2 -- yes --> C3["Mark expired"]
        C2 -- no --> C4["Keep as live"]
        C4 --> C5["Merge near-duplicates<br/>same scope, horizon, abstraction level,<br/>cosine ≥ 0.92"]
        C5 --> C6["Duplicates → superseded_by survivor;<br/>survivor unions links, reinforcement, expiry;<br/>repoint supported_by links from absorbed specific rules"]
        C6 --> C7{"Unreinforced and<br/>older than 60 days?"}
        C7 -- yes --> C8["salience × 0.9"]
        C7 -- no --> C9["Unchanged"]
    end

    subgraph prune["prune with optional scope"]
        P1["Scan expired, superseded, and retired"] --> P2{"updated_at older<br/>than 30 days?"}
        P2 -- yes --> P3["Remove inbound links,<br/>then hard delete"]
        P2 -- no --> P4["Keep"]
    end
```

Merging emits a `ConsolidationReport` with expired, merged, and decayed IDs. Merge survivors are ordered by reinforcement count, salience, then creation time. Prune returns the number of deleted records and also removes their `MemoryEvidence` rows.

## 7. Data model

```mermaid
classDiagram
    class Scope {
        +str tenant_id
        +Optional~str~ user_id
        +Optional~str~ app_id
        +str namespace
    }
    class WisdomRecord {
        +str id
        +Scope scope
        +str trigger_condition
        +str lesson
        +list~str~ tags
        +float salience
        +Horizon horizon
        +MemoryStatus status
        +int reinforcement_count
        +datetime created_at
        +datetime updated_at
        +Optional~datetime~ last_reinforced_at
        +Optional~datetime~ expires_at
        +int abstraction_level
        +list~MemoryLink~ links
        +Optional~str~ rule_key
        +Optional~str~ retirement_reason
    }
    class MemoryLink {
        +MemoryLinkType type
        +str memory_id
    }
    class MemoryLinkType {
        <<enumeration>>
        superseded_by
        supported_by
    }
    class WisdomCandidate {
        +str trigger_condition
        +str lesson
        +float salience
        +Horizon horizon
        +Optional~int~ ttl_seconds
        +list~str~ tags
    }
    class ExtractionCandidate {
        +WisdomCandidate specific
        +list~str~ specific_anchors
        +Optional~WisdomCandidate~ generic
    }
    class ExplicitMemory {
        +str trigger_condition
        +str lesson
        +list~str~ tags
        +list~str~ specific_anchors
        +Optional~WisdomCandidate~ generic
    }
    class EventPayload {
        +Scope scope
        +str event_type
        +Optional~str~ title
        +Optional~str~ description
        +Optional~str~ location
        +list~str~ attendees
        +dict data
        +Optional~datetime~ occurred_at
    }
    class DocumentSource {
        +str id
        +Scope scope
        +str document_key
        +str title
        +DocumentKind kind
        +Optional~str~ source_uri
        +Optional~datetime~ effective_at
        +datetime ingested_at
        +DocumentStatus status
        +Optional~str~ error
        +Optional~DocumentProcessingStats~ stats
    }
    class DocumentChunk {
        +str id
        +str document_id
        +int ordinal
        +str text
        +Optional~str~ section
        +Optional~int~ page
    }
    class MemoryEvidence {
        +str id
        +str memory_id
        +str origin_kind
        +str source_id
        +Optional~str~ document_id
        +Optional~str~ chunk_id
        +Optional~str~ quote
        +Optional~str~ section
        +Optional~int~ page
        +Optional~str~ document_title
        +bool active
        +datetime created_at
        +Optional~datetime~ withdrawn_at
    }
    class RecallHit {
        +WisdomRecord record
        +float score
        +str source
        +list~MemoryEvidence~ evidence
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
        retired
    }
    class DocumentKind {
        <<enumeration>>
        sop
        policy
        contract
        email
        note
        other
    }
    class DocumentStatus {
        <<Literal>>
        pending
        processing
        ready
        failed
    }

    WisdomRecord --> Scope
    WisdomRecord --> Horizon
    WisdomRecord --> MemoryStatus
    WisdomRecord --> MemoryLink
    MemoryLink --> MemoryLinkType
    EventPayload --> Scope
    DocumentSource --> Scope
    DocumentSource --> DocumentKind
    DocumentSource --> DocumentStatus
    DocumentSource --> DocumentChunk
    MemoryEvidence --> WisdomRecord
    MemoryEvidence --> DocumentSource
    MemoryEvidence --> DocumentChunk
    RecallHit --> WisdomRecord
    RecallHit --> MemoryEvidence
    WisdomCandidate ..> WisdomRecord : becomes on ADD
    ExtractionCandidate --> WisdomCandidate
    ExplicitMemory --> WisdomCandidate
```

`MemoryStatus.retired` and `WisdomRecord.retirement_reason` exist in the model and schema, and `prune()` scans retired records, but no current pipeline transition sets `retired`; it is reserved for explicit retirement flows. `DocumentProcessingStats` records chunks processed, procedures extracted, LLM/embedding calls, prompt/completion/embedding/total tokens, whether token usage was estimated, and duration.

## 8. Record lifecycle

```mermaid
stateDiagram-v2
    [*] --> active: ADD, direct save, or merge survivor
    active --> active: UPDATE, NOOP, decay
    active --> superseded: SUPERSEDE or near-duplicate merge
    active --> expired: expires_at passes (consolidate)
    superseded --> [*]: prune after 30 days
    expired --> [*]: prune after 30 days
    retired --> [*]: prune after 30 days
```

Expired records that have not been consolidated yet are still `active` in storage, but `recall()`, `list_memories()`, and reconciliation already ignore them because they check `expires_at` at read time. `retired` is a valid status and is pruned, but nothing currently transitions records into it.

## 9. SQLite storage

Tables and indexes created by Alembic migrations packaged with marma. Pending migrations run when `SQLiteStore` opens the database, and the database runs in WAL mode.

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
        text tags "JSON list"
        real salience
        text horizon
        text status
        integer reinforcement_count
        text created_at
        text updated_at
        text last_reinforced_at
        text expires_at
        integer abstraction_level
        text links "JSON typed links"
        blob embedding
        text rule_key
        text retirement_reason
    }
    MEMORIES_FTS {
        text id "UNINDEXED"
        string body "column text; trigger_condition + lesson, porter unicode61"
    }
    DOCUMENTS {
        text id PK
        text tenant_id
        text user_id
        text app_id
        text namespace
        text document_key
        text title
        text kind
        text source_uri
        text effective_at
        text ingested_at
        text status
        text error
        text processing_stats "JSON stats"
    }
    DOCUMENT_CHUNKS {
        text id PK
        text document_id FK
        integer ordinal
        text section
        integer page
        string body "column text"
    }
    MEMORY_EVIDENCE {
        text id PK
        text memory_id FK
        text origin_kind
        text source_id
        text document_id
        text chunk_id
        text quote
        text section
        integer page
        text document_title
        boolean active
        text created_at
        text withdrawn_at
    }

    MEMORIES ||--o{ MEMORY_EVIDENCE : "cited by"
    DOCUMENTS ||--o{ DOCUMENT_CHUNKS : "split into"
    DOCUMENTS ||--o{ MEMORY_EVIDENCE : "supports"
    DOCUMENT_CHUNKS ||--o{ MEMORY_EVIDENCE : "quoted from"
    MEMORIES ||--|| MEMORIES_FTS : "indexed by id"
```

- `MEMORIES_FTS` and `DOCUMENT_CHUNKS` each have a column named `text` in SQLite; the ER diagram calls it `body` because `text` is a reserved token in Mermaid ER syntax.
- `META` stores `embedding_model` and `dimensions`. Opening the database with different values raises a `ConfigurationError`.
- Migrations: `0001_initial_schema`, `0002_generalized_memories` (adds `abstraction_level` and JSON `links`, backfills and drops `superseded_by`), `0003_documents` (adds `rule_key`, `retirement_reason`, and the three document/evidence tables), `0004_document_processing` (document status/error), `0005_document_usage` (`processing_stats`), `0006_independent_document_sources` (drops version uniqueness), and `0007_remove_document_version_metadata` (drops version/content-hash columns and evidence version metadata).
- The migration runner safely baselines a known legacy database that already has the complete initial schema but an empty or missing Alembic revision, then applies pending migrations. It does not baseline partial or already-generalized schemas.
- `idx_memories_scope` covers `(tenant_id, namespace, app_id, user_id, status)`. `idx_documents_scope_key` covers `(tenant_id, namespace, app_id, user_id, document_key)`. `idx_document_chunks_doc` covers `(document_id, ordinal)`. `idx_memory_evidence_memory` covers `(memory_id, active)` and `idx_memory_evidence_document` covers `(document_id, active)`.
- `embedding` is a float32 array stored as bytes. Vector search scans active embeddings for the scope and scores them with NumPy; there is no vector index.
- SQLite CRUD uses SQLAlchemy ORM mappings in `stores/orm.py`. The FTS5 `MATCH`/`bm25()` query remains parameterized SQL because SQLite FTS5 ranking is not represented by the ORM. The FTS table indexes `trigger_condition` plus `lesson` and is updated on every add/update/delete.
- `links` is stored as JSON on each memory. Links are exact-scope and cleaned when records are deleted or pruned. Memory deletes also remove the deleted memories' `MemoryEvidence`; document deletes remove chunks, evidence, and memories left without active evidence.
- `tags` is a JSON list; writes choose at most four tags from the allowed vocabulary.
- `abstraction_level` is `0` (specific) or `1` (generic). Both are independently searchable in the same scope; reconciliation and consolidation compare only records at the same level.
- `DOCUMENTS.status` is `pending`, `processing`, `ready`, or `failed`. `DocumentIngestResult.status` is instead `ingested`, `empty`, or `scheduled`.

## 10. Runtime configuration

```mermaid
flowchart LR
    Env["Environment<br/>MARMA_*"] --> Settings["MarmaSettings"]
    Overrides["create_engine() arguments<br/>db_path, llm, embedder, configs"] --> Factory["create_engine()"]
    Settings --> Factory
    Settings --> MCPSettings["MarmaMCPSettings<br/>MARMA_MCP_* scope defaults"]
    Factory --> Engine["MarmaEngine"]
    Factory --> Store["SQLiteStore(db_path)"]
    Factory --> LLM["OpenAI/LiteLLM LLMProvider<br/>or custom LLMProvider"]
    Factory --> Emb["OpenAI/LiteLLM EmbeddingProvider<br/>or custom EmbeddingProvider"]
    MCPSettings --> MCP["marma-mcp<br/>one fixed scope"]
    Engine --> Docs["Document pipeline<br/>document_token_limit"]
```

Constructor arguments take precedence where accepted: `create_engine(settings=...)` supplies the base configuration, `db_path` overrides the database path, and `llm`/`embedder` replace the configured providers. Missing configuration raises a `ConfigurationError` that names the variable to set. `settings.py` reads `MARMA_PROVIDER` (default `openai`), `MARMA_API_KEY` (required for `openai` unless `MARMA_BASE_URL` is set), `MARMA_BASE_URL` (unset), `MARMA_LLM_MODEL` (default `gpt-6-luna`), `MARMA_EMBEDDING_MODEL` (default `text-embedding-3-small`), `MARMA_EMBEDDING_DIMENSIONS` (unset; the `openai` provider defaults to 1536 and `litellm` requires it), `MARMA_DOCUMENT_TOKEN_LIMIT` (default 1,000,000), and `MARMA_DB_PATH` (default `data/marma.db`). The MCP server maps `MARMA_MCP_TENANT_ID` (default `default`), `MARMA_MCP_USER_ID`, `MARMA_MCP_APP_ID`, and `MARMA_MCP_NAMESPACE` (default `default`).

## 11. Interfaces

- **Python library:** `MarmaEngine` exposes recall, advise, remember, store_memory, import_memories, update_memory, ingest_event, document ingest/list/read/forget, maintenance, and `close()`. `create_engine()` builds the default SQLite-backed engine.
- **MCP server (`marma-mcp` / `python -m marma.mcp`):** one process serves one configured scope. Tools include `recall`, `list_memories`, `advise`, `remember`, `store_memory`, `ingest_event`, `ingest_document` (schedules text), `list_documents`, `read_source`, `forget`, `consolidate`, and `prune`. See [docs/mcp.md](mcp.md).
- **CLI (`marma`):** local setup/demo and document management (`marma docs add|list|show|remove`). Pass explicit file paths to ingest `.md`, `.markdown`, `.txt`, and PDFs with embedded text.
