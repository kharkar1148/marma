import asyncio
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from marma import maintenance
from marma.document_files import chunk_pdf
from marma.documents import (
    MAX_DOCUMENT_CHARS,
    MAX_DOCUMENT_CHUNKS,
    ChunkDraft,
    CompiledProcedures,
    DocumentForgetResult,
    DocumentIngestResult,
    DocumentSummary,
    ProcedureCandidate,
    chunk_text,
    compile_chunk,
    normalize_document_text,
    procedure_messages,
    slugify,
)
from marma.errors import ConfigurationError, DocumentTokenLimitExceeded
from marma.maintenance import ConsolidationReport, MaintenanceConfig
from marma.models import (
    DocumentChunk,
    DocumentKind,
    DocumentProcessingStats,
    DocumentSource,
    EventPayload,
    ExplicitMemory,
    Horizon,
    MemoryEvidence,
    MemoryLink,
    MemoryLinkType,
    MemoryStatus,
    RecallHit,
    Scope,
    WisdomCandidate,
    WisdomRecord,
)
from marma.protocols import (
    DocumentStore,
    EmbeddingProvider,
    LLMProvider,
    MemoryStore,
    TransactionalDocumentStore,
)
from marma.ranking import RankingConfig, reciprocal_rank_fusion, score_records
from marma.reconciliation import (
    PendingCandidate,
    ReconciliationAction,
    ReconciliationConfig,
    ReconciliationDecision,
    decide_actions,
    extract_candidates,
    validate_decision,
)
from marma.salience import SalienceGate, event_to_text
from marma.synthesis import Recommendation, synthesize
from marma.tags import ALLOWED_TAGS
from marma.token_budget import (
    DEFAULT_DOCUMENT_TOKEN_LIMIT,
    MAX_DOCUMENT_COMPLETION_TOKENS_PER_CALL,
    estimate_embedding_tokens,
    estimate_prompt_tokens,
)
from marma.usage import reset_usage_sink, set_usage_sink

logger = logging.getLogger(__name__)

MAX_MEMORY_CHARS = 500
MAX_TAGS_PER_MEMORY = 4
DOCUMENT_RECONCILIATION_BATCH_SIZE = 50
MAX_CONCURRENT_DOCUMENT_TASKS = 10

EXPLICIT_MEMORY_PROMPT = """The user explicitly asked to remember the text you receive.
Return one faithful, concrete specific memory. Preserve named products, services,
organizations, projects, and model numbers from the source in its trigger and lesson.
Also return `specific_anchors`: exact identifying phrases copied from the source that
must remain searchable on this specific memory (up to 3 concise phrases). Never replace a
named entity with a broad category in the specific memory.
- trigger_condition: the situation in which this memory is useful, in under 12 words.
- lesson: the memory itself, concise and faithful to the text. Do not add facts.
- tags: up to 3 tags copied exactly from the allowed list. Never invent a tag.
If the caller asks for generalization, you MUST provide `generic` when the source states
a repeatable action or cause-and-effect rule, even if it gives only one named example.
Generalize to the narrowest safe broader category. Remove one-off entity/project names but
preserve conditions that make the rule valid. Return null only for isolated facts or unsafe
generalizations. Example: a BahnCard 25 auto-renewal instruction supports a generic rule
about auto-renewing subscriptions the user does not intend to continue.

Allowed tags: {allowed}"""


class IngestResult(BaseModel):
    skipped_reason: str | None = None
    added: list[str] = Field(default_factory=list)
    updated: list[str] = Field(default_factory=list)
    superseded: list[str] = Field(default_factory=list)
    unchanged: list[str] = Field(default_factory=list)


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class _StagedDocument:
    scope: Scope
    document: DocumentSource
    chunks: Sequence[DocumentChunk]


class _DocumentAborted(Exception):
    """Raised internally when a document is deleted while still processing."""


class _MeteredLLM:
    """Meter document LLM calls and refuse requests that exceed the token budget."""

    def __init__(
        self,
        inner: LLMProvider,
        stats: DocumentProcessingStats,
        *,
        token_limit: int,
    ) -> None:
        self._inner = inner
        self._stats = stats
        self._token_limit = token_limit

    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
        max_completion_tokens: int | None = None,
    ) -> T:
        prompt_reserve = estimate_prompt_tokens(messages, response_model)
        remaining = self._token_limit - self._stats.total_tokens
        completion_limit = min(
            MAX_DOCUMENT_COMPLETION_TOKENS_PER_CALL,
            remaining - prompt_reserve,
            (
                max_completion_tokens
                if max_completion_tokens is not None
                else MAX_DOCUMENT_COMPLETION_TOKENS_PER_CALL
            ),
        )
        if completion_limit < 1:
            raise DocumentTokenLimitExceeded(
                f"Document token limit ({self._token_limit:,}) reached; "
                f"{self._stats.total_tokens:,} tokens used and the next request "
                f"needs an input reserve of about {prompt_reserve:,} tokens."
            )

        tokens_before = self._stats.total_tokens
        self._stats.llm_calls += 1
        token = set_usage_sink(self._stats)
        try:
            response = await self._inner.extract(
                messages=messages,
                response_model=response_model,
                max_completion_tokens=completion_limit,
            )
        finally:
            reset_usage_sink(token)

        if self._stats.total_tokens == tokens_before:
            # Charge the full reserved output limit when actual usage is unavailable.
            self._stats.prompt_tokens += prompt_reserve
            self._stats.completion_tokens += completion_limit
            self._stats.total_tokens += prompt_reserve + completion_limit
            self._stats.token_usage_estimated = True
        if self._stats.total_tokens > self._token_limit:
            raise DocumentTokenLimitExceeded(
                f"Document used {self._stats.total_tokens:,} tokens, exceeding its "
                f"configured limit of {self._token_limit:,}."
            )
        return response


def _clean_tags(tags: Sequence[str]) -> list[str]:
    """Trim, drop blanks, and de-duplicate tags case-insensitively."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        value = tag.strip()
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            cleaned.append(value)
    return cleaned


def _allowlist(tags: Sequence[str]) -> dict[str, str]:
    """Map casefolded tags to their canonical spelling."""
    return {tag.casefold(): tag for tag in _clean_tags(tags)}


def _choose_tags(candidates: Sequence[str], allowed: Mapping[str, str]) -> list[str]:
    """Keep up to MAX_TAGS_PER_MEMORY tags that are in the allowlist, canonicalised."""
    chosen: list[str] = []
    seen: set[str] = set()
    for tag in _clean_tags(candidates):
        key = tag.casefold()
        if key in seen or key not in allowed:
            continue
        seen.add(key)
        chosen.append(allowed[key])
        if len(chosen) == MAX_TAGS_PER_MEMORY:
            break
    return chosen


class MarmaEngine:
    def __init__(
        self,
        *,
        store: MemoryStore,
        llm: LLMProvider,
        embedder: EmbeddingProvider,
        documents: DocumentStore | None = None,
        salience: SalienceGate | None = None,
        reconciliation: ReconciliationConfig | None = None,
        ranking: RankingConfig | None = None,
        maintenance: MaintenanceConfig | None = None,
        clock: Callable[[], datetime] = _utc_now,
        document_token_limit: int = DEFAULT_DOCUMENT_TOKEN_LIMIT,
    ) -> None:
        self._store = store
        self._llm = llm
        self._embedder = embedder
        if documents is not None:
            self._documents: DocumentStore | None = documents
        elif isinstance(store, DocumentStore):
            self._documents = store
        else:
            self._documents = None
        self._salience = salience or SalienceGate()
        self._reconciliation = reconciliation or ReconciliationConfig()
        self._ranking = ranking or RankingConfig()
        self._maintenance = maintenance or MaintenanceConfig()
        self._clock = clock
        if document_token_limit < 1:
            raise ValueError("document_token_limit must be a positive integer")
        self._document_token_limit = document_token_limit
        self._background_tasks: set[asyncio.Task[DocumentIngestResult | None]] = set()
        self._document_tasks: dict[str, asyncio.Task[DocumentIngestResult | None]] = {}
        self._document_semaphore = asyncio.Semaphore(MAX_CONCURRENT_DOCUMENT_TASKS)

    def _require_documents(self) -> DocumentStore:
        if self._documents is None:
            raise ConfigurationError("This memory store does not support document provenance.")
        return self._documents

    def _require_transactional_documents(self) -> TransactionalDocumentStore:
        documents = self._require_documents()
        if not isinstance(documents, TransactionalDocumentStore) or documents is not self._store:
            raise ConfigurationError(
                "Document ingestion and deletion require one store that supports "
                "transactions for both memories and documents."
            )
        return documents

    async def _ensure_document_processing(self, document_id: str) -> None:
        documents = self._require_documents()
        current = await documents.get_document(document_id)
        if current is None or current.status != "processing":
            raise _DocumentAborted(document_id)

    async def _attach_evidence(
        self,
        memory_id: str,
        *,
        origin_kind: Literal["manual", "event", "experience", "legacy"],
        source_id: str,
        created_at: datetime,
    ) -> None:
        if self._documents is None:
            return
        await self._documents.attach_evidence(
            MemoryEvidence(
                memory_id=memory_id,
                origin_kind=origin_kind,
                source_id=source_id,
                created_at=created_at,
            )
        )

    async def close(self) -> None:
        await self._drain_background_tasks()
        await self._store.close()

    async def _drain_background_tasks(self) -> None:
        tasks = list(self._background_tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def wait_for_documents(self) -> None:
        """Wait for scheduled document processing to finish in this process."""
        await self._drain_background_tasks()

    async def advise(
        self,
        scope: Scope,
        situation: str,
        limit: int = 5,
        *,
        hits: Sequence[RecallHit] | None = None,
    ) -> Recommendation | None:
        if hits is None:
            hits = await self.recall(scope, situation, limit=limit)
        if not hits:
            return None
        return await synthesize(self._llm, situation, hits)

    async def consolidate(self, scope: Scope | None = None) -> ConsolidationReport:
        return await maintenance.consolidate(
            self._store, now=self._clock(), config=self._maintenance, scope=scope
        )

    async def prune(self, scope: Scope | None = None) -> int:
        return await maintenance.prune(
            self._store, now=self._clock(), config=self._maintenance, scope=scope
        )

    async def list_memories(self, scope: Scope) -> list[WisdomRecord]:
        now = self._clock()
        records = await self._store.list_active(scope)
        return [record for record in records if not _is_expired(record, now)]

    async def forget(self, scope: Scope, record_ids: Sequence[str]) -> int:
        owned: list[str] = []
        for record_id in record_ids:
            record = await self._store.get(record_id)
            if record is not None and record.scope == scope:
                owned.append(record_id)
        await self._store.delete(owned)
        return len(owned)

    async def store_memory(
        self,
        scope: Scope,
        text: str,
        *,
        tags: Sequence[str] = (),
        allowed_tags: Sequence[str] | None = None,
        generalize: bool = False,
    ) -> WisdomRecord:
        """Store a memory the user explicitly asked for. It is never dropped.

        The LLM enriches the trigger, lesson, and tags. If enrichment fails or
        returns nothing usable, the text is stored as written. Tags are chosen from
        ``allowed_tags`` (the bundled vocabulary by default) and stored in its spelling.
        """
        if len(text) > MAX_MEMORY_CHARS:
            raise ValueError(f"Memory must be {MAX_MEMORY_CHARS} characters or fewer.")

        allowed = _allowlist(allowed_tags if allowed_tags is not None else ALLOWED_TAGS)
        trigger = lesson = text
        suggested: list[str] = []
        enriched = await self._enrich_explicit(text, allowed, generalize=generalize)
        if enriched is not None:
            trigger = enriched.trigger_condition.strip() or text
            lesson = enriched.lesson.strip() or text
            suggested = enriched.tags

        candidate = WisdomCandidate(
            trigger_condition=trigger,
            lesson=lesson,
            salience=1.0,
            tags=_choose_tags([*tags, *suggested], allowed),
        )
        candidate = _preserve_specific_anchors(
            candidate,
            enriched.specific_anchors if enriched is not None else (),
            text,
        )
        now = self._clock()
        record = _new_record(scope, candidate, now)
        embedding = (await self._embedder.embed([candidate.trigger_condition]))[0]
        await self._store.add(record, embedding)
        manual_source = uuid4().hex
        await self._attach_evidence(
            record.id, origin_kind="manual", source_id=manual_source, created_at=now
        )
        if generalize and enriched is not None and enriched.generic is not None:
            generic = enriched.generic.model_copy(
                update={
                    "tags": _choose_tags(enriched.generic.tags, allowed),
                    "salience": max(enriched.generic.salience, candidate.salience),
                }
            )
            generic_id = await self._reconcile_generic(scope, generic, record.id)
            if generic_id is not None:
                await self._attach_evidence(
                    generic_id, origin_kind="manual", source_id=manual_source, created_at=now
                )
        return record

    async def _enrich_explicit(
        self,
        text: str,
        allowed: Mapping[str, str],
        *,
        generalize: bool,
    ) -> ExplicitMemory | None:
        prompt = EXPLICIT_MEMORY_PROMPT.format(allowed=", ".join(sorted(allowed.values())))
        if not generalize:
            prompt += "\nThe caller did not request generalization; return generic as null."
        try:
            return await self._llm.extract(
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": text},
                ],
                response_model=ExplicitMemory,
            )
        except Exception:
            logger.warning(
                "Could not enrich explicit memory; storing it as written.", exc_info=True
            )
            return None

    async def update_memory(
        self,
        scope: Scope,
        record_id: str,
        *,
        trigger_condition: str | None = None,
        lesson: str | None = None,
        tags: Sequence[str] | None = None,
        allowed_tags: Sequence[str] | None = None,
    ) -> WisdomRecord | None:
        record = await self._store.get(record_id)
        if record is None or record.scope != scope or record.status != MemoryStatus.ACTIVE:
            return None

        changes: dict[str, object] = {"updated_at": self._clock()}
        if trigger_condition is not None:
            changes["trigger_condition"] = trigger_condition
        if lesson is not None:
            changes["lesson"] = lesson
        if tags is not None:
            changes["tags"] = _choose_tags(
                tags, _allowlist(allowed_tags if allowed_tags is not None else ALLOWED_TAGS)
            )
        updated = record.model_copy(update=changes)

        embedding = None
        if trigger_condition is not None:
            embedding = (await self._embedder.embed([trigger_condition]))[0]
        await self._store.update(updated, embedding)
        return updated

    async def import_memories(
        self,
        scope: Scope,
        memories: Sequence[tuple[str, str]],
        *,
        salience: float = 1.0,
    ) -> list[str]:
        """Insert pre-written lessons directly, without an extraction call.

        Each item is a ``(trigger_condition, lesson)`` pair. Triggers are embedded
        and stored as specific, long-term memories. Useful for seeding a demo,
        bulk imports, and migrations from another store.
        """
        cleaned = [
            (trigger.strip(), lesson.strip())
            for trigger, lesson in memories
            if trigger.strip() and lesson.strip()
        ]
        if not cleaned:
            return []
        embeddings = await self._embedder.embed([trigger for trigger, _ in cleaned])
        now = self._clock()
        ids: list[str] = []
        for (trigger, lesson), embedding in zip(cleaned, embeddings, strict=True):
            candidate = WisdomCandidate(
                trigger_condition=trigger,
                lesson=lesson,
                salience=salience,
            )
            record = _new_record(scope, candidate, now)
            await self._store.add(record, embedding)
            await self._attach_evidence(
                record.id, origin_kind="manual", source_id=uuid4().hex, created_at=now
            )
            ids.append(record.id)
        return ids

    async def ingest_event(self, event: EventPayload) -> IngestResult:
        if not self._salience.allows_event(event):
            return IngestResult(skipped_reason="salience")
        return await self._ingest_text(event.scope, event_to_text(event), origin_kind="event")

    async def remember(self, scope: Scope, text: str) -> IngestResult:
        if not self._salience.allows_text(text):
            return IngestResult(skipped_reason="salience")
        return await self._ingest_text(scope, text, origin_kind="experience")

    async def recall(self, scope: Scope, query: str, limit: int = 5) -> list[RecallHit]:
        if not query.strip() or limit <= 0:
            return []
        now = self._clock()
        pool = max(limit * 4, 20)
        embeddings = await self._embedder.embed([query])
        vector_hits = await self._store.vector_search(scope, embeddings[0], pool)
        lexical_hits = await self._store.text_search(scope, query, pool)

        records: dict[str, WisdomRecord] = {}
        vector_ids = _live_ids(vector_hits, records, now)
        lexical_ids = _live_ids(lexical_hits, records, now)

        rrf_scores = reciprocal_rank_fusion([vector_ids, lexical_ids])
        ranked = score_records(records, rrf_scores, now=now, config=self._ranking)
        ranked = [
            (record_id, score * (0.93 if records[record_id].abstraction_level == 1 else 1.0))
            for record_id, score in ranked
        ]
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        ranked = ranked[:limit]

        evidence_by_memory: dict[str, list[MemoryEvidence]] = {}
        if self._documents is not None and ranked:
            evidence_rows = await self._documents.list_evidence(
                [record_id for record_id, _ in ranked]
            )
            for evidence in evidence_rows:
                evidence_by_memory.setdefault(evidence.memory_id, []).append(evidence)

        hits: list[RecallHit] = []
        for record_id, score in ranked:
            in_vector = record_id in vector_ids
            in_lexical = record_id in lexical_ids
            source: Literal["vector", "lexical", "hybrid"] = (
                "hybrid" if in_vector and in_lexical else "vector" if in_vector else "lexical"
            )
            hits.append(
                RecallHit(
                    record=records[record_id],
                    score=score,
                    source=source,
                    evidence=evidence_by_memory.get(record_id, []),
                )
            )
        return hits

    async def ingest_document(
        self,
        scope: Scope,
        *,
        title: str,
        text: str | None = None,
        pdf: bytes | None = None,
        document_key: str | None = None,
        kind: DocumentKind = DocumentKind.SOP,
        source_uri: str | None = None,
        effective_at: datetime | None = None,
    ) -> DocumentIngestResult:
        """Store a source from text or PDF bytes, then compile it into cited procedures."""
        staged = await self._stage_document(
            scope,
            title=title,
            text=text,
            pdf=pdf,
            document_key=document_key,
            kind=kind,
            source_uri=source_uri,
            effective_at=effective_at,
        )
        return await self._process_document(staged)

    async def schedule_document(
        self,
        scope: Scope,
        *,
        title: str,
        text: str | None = None,
        pdf: bytes | None = None,
        document_key: str | None = None,
        kind: DocumentKind = DocumentKind.SOP,
        source_uri: str | None = None,
        effective_at: datetime | None = None,
    ) -> DocumentIngestResult:
        """Persist a source from text or PDF bytes and process it in the background.

        Returns as soon as the source and chunks are stored. Poll
        ``get_document`` or ``list_documents`` for the processing status
        (``pending`` -> ``processing`` -> ``ready`` / ``failed``).
        """
        staged = await self._stage_document(
            scope,
            title=title,
            text=text,
            pdf=pdf,
            document_key=document_key,
            kind=kind,
            source_uri=source_uri,
            effective_at=effective_at,
        )
        self._launch_background(staged)
        document = staged.document
        return DocumentIngestResult(
            document_id=document.id,
            document_key=document.document_key,
            status="scheduled",
        )

    async def resume_pending_documents(self) -> int:
        """Resume source documents left unfinished by a previous process."""
        documents = self._require_transactional_documents()
        unfinished = await documents.unfinished_documents()
        resumed = 0
        for document in unfinished:
            if document.id in self._document_tasks:
                continue
            if document.status == "processing":
                async with documents.document_transaction():
                    current = await documents.get_document(document.id)
                    if current is not None and current.status == "processing":
                        await documents.update_document_status(
                            document.id,
                            "failed",
                            error=(
                                "Processing was interrupted by a restart; "
                                "re-upload the document to retry."
                            ),
                        )
                continue
            staged = _StagedDocument(
                scope=document.scope,
                document=document,
                chunks=await documents.list_chunks(document.id),
            )
            self._launch_background(staged)
            resumed += 1
        return resumed

    def _launch_background(self, staged: _StagedDocument) -> None:
        document_id = staged.document.id
        if document_id in self._document_tasks:
            return
        task: asyncio.Task[DocumentIngestResult | None] = asyncio.create_task(
            self._run_background(staged)
        )
        self._document_tasks[document_id] = task
        self._background_tasks.add(task)

        def _cleanup(done: asyncio.Task[DocumentIngestResult | None]) -> None:
            self._background_tasks.discard(done)
            if self._document_tasks.get(document_id) is done:
                self._document_tasks.pop(document_id, None)

        task.add_done_callback(_cleanup)

    async def _run_background(self, staged: _StagedDocument) -> DocumentIngestResult | None:
        async with self._document_semaphore:
            try:
                return await self._process_document(staged)
            except _DocumentAborted:
                logger.info(
                    "Background document processing aborted for %s (%s): document deleted",
                    staged.document.document_key,
                    staged.document.id,
                )
                return None
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Background document processing failed for %s (%s)",
                    staged.document.document_key,
                    staged.document.id,
                )
                return None
            finally:
                if self._document_tasks.get(staged.document.id) is asyncio.current_task():
                    self._document_tasks.pop(staged.document.id, None)

    async def _stage_document(
        self,
        scope: Scope,
        *,
        title: str,
        text: str | None,
        pdf: bytes | None,
        document_key: str | None,
        kind: DocumentKind,
        source_uri: str | None,
        effective_at: datetime | None,
    ) -> _StagedDocument:
        documents = self._require_transactional_documents()
        if (text is None) == (pdf is None):
            raise ValueError("Provide either document text or PDF bytes.")
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Document title is required.")
        key = slugify(document_key) if document_key else slugify(clean_title)
        if pdf is not None:
            drafts = await chunk_pdf(pdf)
            self._check_pdf_extraction_budget(clean_title, kind, drafts)
        else:
            normalized = normalize_document_text(text or "")
            if len(normalized) > MAX_DOCUMENT_CHARS:
                raise ValueError(f"Document must be {MAX_DOCUMENT_CHARS} characters or fewer.")
            drafts = chunk_text(normalized)
        if not drafts:
            raise ValueError("Document text is empty.")
        if len(drafts) > MAX_DOCUMENT_CHUNKS:
            raise ValueError(f"Document has more than {MAX_DOCUMENT_CHUNKS} chunks.")

        now = self._clock()
        document = DocumentSource(
            scope=scope,
            document_key=key,
            title=clean_title,
            kind=kind,
            source_uri=source_uri,
            effective_at=effective_at,
            ingested_at=now,
            status="pending",
        )
        chunks = [
            DocumentChunk(
                document_id=document.id,
                ordinal=ordinal,
                text=draft.text,
                section=draft.section,
                page=draft.page,
            )
            for ordinal, draft in enumerate(drafts)
        ]

        await documents.add_document(document, chunks)
        return _StagedDocument(
            scope=scope,
            document=document,
            chunks=chunks,
        )

    def _check_pdf_extraction_budget(
        self, title: str, kind: DocumentKind, drafts: Sequence[ChunkDraft]
    ) -> None:
        reserve = sum(
            estimate_prompt_tokens(
                procedure_messages(title=title, kind=kind, chunk=draft, allowed_tags=ALLOWED_TAGS),
                CompiledProcedures,
            )
            + MAX_DOCUMENT_COMPLETION_TOKENS_PER_CALL
            for draft in drafts
        )
        if reserve > self._document_token_limit:
            raise DocumentTokenLimitExceeded(
                f"PDF extraction for {len(drafts):,} chunks reserves {reserve:,} tokens, "
                f"above the per-document limit of {self._document_token_limit:,}. "
                "Export the relevant pages and retry."
            )

    async def _process_document(self, staged: _StagedDocument) -> DocumentIngestResult:
        documents = self._require_transactional_documents()
        scope = staged.scope
        document = staged.document
        now = self._clock()
        started = time.perf_counter()
        stats = DocumentProcessingStats(chunks_total=len(staged.chunks))
        meter = _MeteredLLM(
            self._llm, stats, token_limit=self._document_token_limit
        )
        result = DocumentIngestResult(
            document_id=document.id,
            document_key=document.document_key,
            status="ingested",
        )
        logger.info(
            "Processing document %s (%s): %d chunk(s)",
            document.document_key,
            document.title,
            stats.chunks_total,
        )
        async with documents.document_transaction():
            current = await documents.get_document(document.id)
            if current is None or current.status != "pending":
                return result
            await documents.update_document_status(document.id, "processing")
        try:
            await self._ensure_document_processing(document.id)
            compiled: list[tuple[ProcedureCandidate, DocumentChunk]] = []
            seen: set[str] = set()
            for ordinal, chunk in enumerate(staged.chunks, start=1):
                await self._ensure_document_processing(document.id)
                candidates = await compile_chunk(
                    meter,
                    title=document.title,
                    kind=document.kind,
                    chunk=ChunkDraft(text=chunk.text, section=chunk.section),
                    allowed_tags=ALLOWED_TAGS,
                )
                for extracted in candidates:
                    dedupe_key = extracted.rule_key or (
                        f"{extracted.trigger_condition.casefold()}|"
                        f"{extracted.lesson.casefold()}"
                    )
                    if dedupe_key in seen:
                        continue
                    seen.add(dedupe_key)
                    compiled.append((extracted, chunk))
                stats.chunks_processed = ordinal
                stats.procedures_extracted = len(compiled)
                logger.info(
                    "Document %s: chunk %d/%d done "
                    "(%d procedures, %d LLM calls, %d tokens)",
                    document.document_key,
                    ordinal,
                    stats.chunks_total,
                    stats.procedures_extracted,
                    stats.llm_calls,
                    stats.total_tokens,
                )

            result.status = "ingested" if compiled else "empty"

            pending_with_evidence: list[tuple[PendingCandidate, MemoryEvidence, str | None]] = []
            decisions: dict[int, ReconciliationDecision] = {}
            if compiled:
                await self._ensure_document_processing(document.id)
                allowed = _allowlist(ALLOWED_TAGS)
                embedding_texts = [candidate.trigger_condition for candidate, _ in compiled]
                embedding_reserve = estimate_embedding_tokens(embedding_texts)
                if stats.total_tokens + embedding_reserve > self._document_token_limit:
                    raise DocumentTokenLimitExceeded(
                        f"Document token limit ({self._document_token_limit:,}) would be "
                        f"exceeded by embedding inputs: {stats.total_tokens:,} tokens used, "
                        f"about {embedding_reserve:,} tokens requested."
                    )
                stats.embedding_calls += 1
                stats.embedded_texts += len(compiled)
                tokens_before_embedding = stats.total_tokens
                usage_token = set_usage_sink(stats)
                try:
                    embeddings = await self._embedder.embed(embedding_texts)
                finally:
                    reset_usage_sink(usage_token)
                if stats.total_tokens == tokens_before_embedding:
                    # Custom embedders without usage metadata are charged the estimate.
                    stats.embedding_tokens += embedding_reserve
                    stats.total_tokens += embedding_reserve
                    stats.token_usage_estimated = True
                if stats.total_tokens > self._document_token_limit:
                    raise DocumentTokenLimitExceeded(
                        f"Document used {stats.total_tokens:,} tokens, exceeding its "
                        f"configured limit of {self._document_token_limit:,}."
                    )
                for index, ((procedure, chunk), embedding) in enumerate(
                    zip(compiled, embeddings, strict=True)
                ):
                    wisdom_candidate = WisdomCandidate(
                        trigger_condition=procedure.trigger_condition,
                        lesson=procedure.lesson,
                        salience=procedure.salience,
                        tags=_choose_tags(procedure.tags, allowed),
                    )
                    evidence = MemoryEvidence(
                        memory_id="",
                        origin_kind="document",
                        source_id=document.id,
                        document_id=document.id,
                        chunk_id=chunk.id,
                        quote=procedure.quote,
                        section=(
                            chunk.section
                            if chunk.page is not None
                            else procedure.section or chunk.section
                        ),
                        page=chunk.page,
                        document_title=document.title,
                        created_at=now,
                    )
                    pending = PendingCandidate(
                        index=index,
                        candidate=wisdom_candidate,
                        abstraction_level=0,
                        embedding=list(embedding),
                        neighbors=await self._find_neighbors(scope, embedding, 0),
                    )
                    pending_with_evidence.append((pending, evidence, procedure.rule_key))

                to_reconcile = [
                    pending for pending, _, _ in pending_with_evidence if pending.neighbors
                ]
                for start in range(0, len(to_reconcile), DOCUMENT_RECONCILIATION_BATCH_SIZE):
                    batch = to_reconcile[
                        start : start + DOCUMENT_RECONCILIATION_BATCH_SIZE
                    ]
                    decisions.update(await decide_actions(meter, batch))
            memory_result = IngestResult()
            async with documents.document_transaction():
                await self._ensure_document_processing(document.id)
                for pending, evidence, rule_key in pending_with_evidence:
                    decision = validate_decision(decisions.get(pending.index), pending)
                    if decision.action == ReconciliationAction.UPDATE:
                        decision = decision.model_copy(
                            update={"action": ReconciliationAction.SUPERSEDE}
                        )
                    if decision.action == ReconciliationAction.NOOP:
                        target = await self._store.get(decision.target_id or "")
                        if target is not None and not await documents.list_evidence(
                            [target.id], active_only=False
                        ):
                            await documents.attach_evidence(
                                MemoryEvidence(
                                    memory_id=target.id,
                                    origin_kind="legacy",
                                    source_id=target.id,
                                    created_at=now,
                                )
                            )
                    memory_id = await self._apply(
                        scope,
                        pending,
                        decision,
                        now,
                        memory_result,
                        rule_key=rule_key,
                    )
                    if memory_id is not None:
                        await documents.attach_evidence(
                            evidence.model_copy(update={"memory_id": memory_id})
                        )
                stats.duration_seconds = round(time.perf_counter() - started, 3)
                await documents.update_document_status(document.id, "ready", stats=stats)
            result.created.extend(memory_result.added)
            result.unchanged.extend(memory_result.unchanged)
            result.superseded.extend(memory_result.superseded)

        except _DocumentAborted:
            logger.info(
                "Document %s (%s) was deleted during processing; aborting",
                document.document_key,
                document.id,
            )
            return result
        except Exception as exc:
            stats.duration_seconds = round(time.perf_counter() - started, 3)
            error = f"{type(exc).__name__}: {exc}"
            await documents.update_document_status(
                document.id, "failed", error=error[:1000], stats=stats
            )
            logger.error(
                "Document %s failed after %d/%d chunks, %d LLM calls, %d tokens "
                "in %.2fs: %s",
                document.document_key,
                stats.chunks_processed,
                stats.chunks_total,
                stats.llm_calls,
                stats.total_tokens,
                stats.duration_seconds,
                error,
            )
            raise
        result.stats = stats
        logger.info(
            "Processed document %s: %d/%d chunks, %d procedures, %d LLM calls, "
            "%d tokens (%d prompt, %d completion), %d embedding calls (%d texts) "
            "in %.2fs",
            document.document_key,
            stats.chunks_processed,
            stats.chunks_total,
            stats.procedures_extracted,
            stats.llm_calls,
            stats.total_tokens,
            stats.prompt_tokens,
            stats.completion_tokens,
            stats.embedding_calls,
            stats.embedded_texts,
            stats.duration_seconds,
        )
        return result

    async def list_documents(self, scope: Scope) -> list[DocumentSummary]:
        documents = self._require_documents()
        summaries: list[DocumentSummary] = []
        for document in await documents.list_documents(scope):
            records = await documents.memories_from_document(document.id)
            rule_count = sum(1 for record in records if record.status == MemoryStatus.ACTIVE)
            summaries.append(
                DocumentSummary(
                    document_id=document.id,
                    document_key=document.document_key,
                    title=document.title,
                    kind=document.kind,
                    effective_at=document.effective_at,
                    ingested_at=document.ingested_at,
                    status=document.status,
                    error=document.error,
                    rule_count=rule_count,
                    stats=document.stats,
                )
            )
        return summaries

    async def get_document(self, scope: Scope, document_id: str) -> DocumentSource | None:
        documents = self._require_documents()
        document = await documents.get_document(document_id)
        if document is None or document.scope != scope:
            return None
        return document

    async def read_source(
        self, scope: Scope, document_id: str, chunk_id: str
    ) -> tuple[DocumentSource, DocumentChunk] | None:
        documents = self._require_documents()
        document = await self.get_document(scope, document_id)
        if document is None:
            return None
        chunk = await documents.get_chunk(chunk_id)
        if chunk is None or chunk.document_id != document.id:
            return None
        return document, chunk

    async def list_document_chunks(
        self, scope: Scope, document_id: str
    ) -> list[DocumentChunk]:
        documents = self._require_documents()
        if await self.get_document(scope, document_id) is None:
            return []
        return await documents.list_chunks(document_id)

    async def list_document_memories(
        self, scope: Scope, document_id: str
    ) -> list[WisdomRecord]:
        documents = self._require_documents()
        if await self.get_document(scope, document_id) is None:
            return []
        return await documents.memories_from_document(document_id)

    async def forget_document(
        self, scope: Scope, document_id: str
    ) -> DocumentForgetResult:
        documents = self._require_transactional_documents()
        document = await documents.get_document(document_id)
        if document is None or document.scope != scope:
            return DocumentForgetResult(document_id=document_id)
        task = self._document_tasks.pop(document_id, None)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        async with documents.document_transaction():
            document = await documents.get_document(document_id)
            if document is None or document.scope != scope:
                return DocumentForgetResult(document_id=document_id)
            affected_ids, evidence_removed = await documents.delete_document_evidence(document_id)
            memory_ids_to_delete: list[str] = []
            for memory_id in affected_ids:
                remaining = await documents.list_evidence([memory_id], active_only=True)
                if remaining:
                    continue
                record = await self._store.get(memory_id)
                if record is None:
                    continue
                memory_ids_to_delete.append(memory_id)
            if memory_ids_to_delete:
                await self._store.delete(memory_ids_to_delete)
            await documents.delete_document(document_id)
        return DocumentForgetResult(
            document_id=document_id,
            memories_deleted=len(memory_ids_to_delete),
            evidence_removed=evidence_removed,
        )

    async def _ingest_text(
        self,
        scope: Scope,
        text: str,
        *,
        origin_kind: Literal["experience", "event"] = "experience",
    ) -> IngestResult:
        extracted = await extract_candidates(self._llm, text)
        to_embed: list[tuple[WisdomCandidate, Literal[0, 1], int | None]] = []
        generic_parent: dict[int, int] = {}
        for pair in extracted:
            specific = _preserve_specific_anchors(pair.specific, pair.specific_anchors, text)
            if not self._salience.allows_candidate(specific):
                continue
            specific_index = len(to_embed)
            to_embed.append((specific, 0, None))
            if pair.generic is not None:
                generic = pair.generic.model_copy(
                    update={"salience": max(pair.generic.salience, specific.salience)}
                )
                generic_index = len(to_embed)
                to_embed.append((generic, 1, specific_index))
                generic_parent[generic_index] = specific_index

        if not to_embed:
            return IngestResult(skipped_reason="no_candidates")

        embeddings = await self._embedder.embed(
            [candidate.trigger_condition for candidate, _, _ in to_embed]
        )
        pending: list[PendingCandidate] = []
        for index, ((candidate, level, _), embedding) in enumerate(
            zip(to_embed, embeddings, strict=True)
        ):
            pending.append(
                PendingCandidate(
                    index=index,
                    candidate=candidate,
                    abstraction_level=level,
                    embedding=list(embedding),
                    neighbors=await self._find_neighbors(scope, embedding, level),
                )
            )

        to_reconcile = [item for item in pending if item.neighbors]
        decisions: dict[int, ReconciliationDecision] = {}
        if to_reconcile:
            decisions = await decide_actions(self._llm, to_reconcile)

        result = IngestResult()
        now = self._clock()
        source_id = uuid4().hex
        resolved_ids: dict[int, str] = {}
        for item in pending:
            if item.abstraction_level != 0:
                continue
            decision = validate_decision(decisions.get(item.index), item)
            record_id = await self._apply(scope, item, decision, now, result)
            if record_id is not None:
                resolved_ids[item.index] = record_id
                await self._attach_evidence(
                    record_id, origin_kind=origin_kind, source_id=source_id, created_at=now
                )
        for item in pending:
            if item.abstraction_level != 1:
                continue
            specific_id = resolved_ids.get(generic_parent[item.index])
            if specific_id is None:
                continue
            decision = validate_decision(decisions.get(item.index), item)
            generic_id = await self._apply(
                scope, item, decision, now, result, supported_by=specific_id
            )
            if generic_id is not None:
                await self._attach_evidence(
                    generic_id, origin_kind=origin_kind, source_id=source_id, created_at=now
                )
        return result

    async def _find_neighbors(
        self, scope: Scope, embedding: Sequence[float], abstraction_level: int
    ) -> list[tuple[WisdomRecord, float]]:
        config = self._reconciliation
        now = self._clock()
        hits = await self._store.vector_search(
            scope, embedding, config.top_k, abstraction_level=abstraction_level
        )
        return [
            (record, similarity)
            for record, similarity in hits
            if similarity >= config.min_similarity and not _is_expired(record, now)
        ]

    async def _apply(
        self,
        scope: Scope,
        item: PendingCandidate,
        decision: ReconciliationDecision,
        now: datetime,
        result: IngestResult,
        *,
        supported_by: str | None = None,
        rule_key: str | None = None,
    ) -> str | None:
        if decision.action == ReconciliationAction.ADD:
            record = _new_record(
                scope,
                item.candidate,
                now,
                abstraction_level=item.abstraction_level,
                supported_by=supported_by,
                rule_key=rule_key,
            )
            await self._store.add(record, item.embedding)
            result.added.append(record.id)
            return record.id

        target = await self._store.get(decision.target_id or "")
        if target is None:
            return None

        if decision.action == ReconciliationAction.UPDATE:
            updated = _reinforce(target, now).model_copy(
                update={
                    "trigger_condition": item.candidate.trigger_condition,
                    "lesson": item.candidate.lesson,
                    "salience": max(target.salience, item.candidate.salience),
                    "links": _add_support_link(target.links, supported_by),
                    "rule_key": target.rule_key or rule_key,
                }
            )
            await self._store.update(updated, item.embedding)
            result.updated.append(target.id)
            return target.id
        elif decision.action == ReconciliationAction.SUPERSEDE:
            record = _new_record(
                scope,
                item.candidate,
                now,
                abstraction_level=item.abstraction_level,
                supported_by=supported_by,
                rule_key=rule_key,
            )
            await self._store.add(record, item.embedding)
            superseded = target.model_copy(
                update={
                    "status": MemoryStatus.SUPERSEDED,
                    "links": _add_link(
                        target.links,
                        MemoryLink(type=MemoryLinkType.SUPERSEDED_BY, memory_id=record.id),
                    ),
                    "updated_at": now,
                }
            )
            await self._store.update(superseded)
            result.added.append(record.id)
            result.superseded.append(target.id)
            return record.id
        elif decision.action == ReconciliationAction.NOOP:
            unchanged = _reinforce(target, now).model_copy(
                update={
                    "links": _add_support_link(target.links, supported_by),
                    "rule_key": target.rule_key or rule_key,
                }
            )
            await self._store.update(unchanged)
            result.unchanged.append(target.id)
            return target.id
        return None

    async def _reconcile_generic(
        self,
        scope: Scope,
        candidate: WisdomCandidate,
        specific_id: str,
    ) -> str | None:
        if not self._salience.allows_candidate(candidate):
            return None
        embedding = (await self._embedder.embed([candidate.trigger_condition]))[0]
        pending = PendingCandidate(
            index=0,
            candidate=candidate,
            abstraction_level=1,
            embedding=list(embedding),
            neighbors=await self._find_neighbors(scope, embedding, 1),
        )
        decisions = await decide_actions(self._llm, [pending]) if pending.neighbors else {}
        result = IngestResult()
        return await self._apply(
            scope,
            pending,
            validate_decision(decisions.get(0), pending),
            self._clock(),
            result,
            supported_by=specific_id,
        )


def _is_expired(record: WisdomRecord, now: datetime) -> bool:
    return record.expires_at is not None and record.expires_at <= now


def _live_ids(
    hits: Sequence[tuple[WisdomRecord, float]],
    records: dict[str, WisdomRecord],
    now: datetime,
) -> list[str]:
    ids: list[str] = []
    for record, _ in hits:
        if _is_expired(record, now):
            continue
        records[record.id] = record
        ids.append(record.id)
    return ids


def _new_record(
    scope: Scope,
    candidate: WisdomCandidate,
    now: datetime,
    *,
    abstraction_level: Literal[0, 1] = 0,
    supported_by: str | None = None,
    rule_key: str | None = None,
) -> WisdomRecord:
    if candidate.ttl_seconds is not None:
        horizon = Horizon.SHORT_TERM
        expires_at = now + timedelta(seconds=candidate.ttl_seconds)
    else:
        horizon = Horizon.LONG_TERM
        expires_at = None
    return WisdomRecord(
        scope=scope,
        trigger_condition=candidate.trigger_condition,
        lesson=candidate.lesson,
        tags=candidate.tags,
        salience=candidate.salience,
        horizon=horizon,
        created_at=now,
        updated_at=now,
        expires_at=expires_at,
        abstraction_level=abstraction_level,
        links=_add_support_link([], supported_by),
        rule_key=rule_key,
    )


def _add_link(links: Sequence[MemoryLink], link: MemoryLink) -> list[MemoryLink]:
    if any(
        existing.type == link.type and existing.memory_id == link.memory_id for existing in links
    ):
        return list(links)
    return [*links, link]


def _add_support_link(links: Sequence[MemoryLink], memory_id: str | None) -> list[MemoryLink]:
    if memory_id is None:
        return list(links)
    return _add_link(
        links,
        MemoryLink(type=MemoryLinkType.SUPPORTED_BY, memory_id=memory_id),
    )


def _preserve_specific_anchors(
    candidate: WisdomCandidate,
    anchors: Sequence[str],
    source: str,
) -> WisdomCandidate:
    """Keep exact, source-grounded identifiers searchable on specific memories."""
    source_folded = source.casefold()
    trigger = candidate.trigger_condition
    lesson = candidate.lesson
    seen: set[str] = set()
    for raw_anchor in anchors[:3]:
        anchor = raw_anchor.strip()
        key = anchor.casefold()
        if not anchor or key in seen or key not in source_folded:
            continue
        seen.add(key)
        if key not in trigger.casefold():
            trigger = f"{trigger} ({anchor})"
        if key not in lesson.casefold():
            lesson = f"{lesson} (for {anchor})"
    if trigger == candidate.trigger_condition and lesson == candidate.lesson:
        return candidate
    return candidate.model_copy(update={"trigger_condition": trigger, "lesson": lesson})


def _reinforce(record: WisdomRecord, now: datetime) -> WisdomRecord:
    return record.model_copy(
        update={
            "reinforcement_count": record.reinforcement_count + 1,
            "last_reinforced_at": now,
            "updated_at": now,
        }
    )
