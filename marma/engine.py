from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field

from marma import maintenance
from marma.maintenance import ConsolidationReport, MaintenanceConfig
from marma.models import (
    EventPayload,
    Horizon,
    MemoryStatus,
    RecallHit,
    Scope,
    WisdomCandidate,
    WisdomRecord,
)
from marma.protocols import EmbeddingProvider, LLMProvider, MemoryStore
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


class IngestResult(BaseModel):
    skipped_reason: str | None = None
    added: list[str] = Field(default_factory=list)
    updated: list[str] = Field(default_factory=list)
    superseded: list[str] = Field(default_factory=list)
    unchanged: list[str] = Field(default_factory=list)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class MarmaEngine:
    def __init__(
        self,
        *,
        store: MemoryStore,
        llm: LLMProvider,
        embedder: EmbeddingProvider,
        salience: SalienceGate | None = None,
        reconciliation: ReconciliationConfig | None = None,
        ranking: RankingConfig | None = None,
        maintenance: MaintenanceConfig | None = None,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._store = store
        self._llm = llm
        self._embedder = embedder
        self._salience = salience or SalienceGate()
        self._reconciliation = reconciliation or ReconciliationConfig()
        self._ranking = ranking or RankingConfig()
        self._maintenance = maintenance or MaintenanceConfig()
        self._clock = clock

    async def close(self) -> None:
        await self._store.close()

    async def advise(self, scope: Scope, situation: str, limit: int = 5) -> Recommendation | None:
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

    async def store_memory(self, scope: Scope, text: str) -> WisdomRecord:
        """Store text as a memory verbatim, without LLM extraction.

        Callers decide what the text says and how to phrase it; marma stores it
        as written and uses it as both the record's trigger and its lesson.
        """
        candidate = WisdomCandidate(trigger_condition=text, lesson=text, salience=1.0)
        record = _new_record(scope, candidate, self._clock())
        embedding = (await self._embedder.embed([text]))[0]
        await self._store.add(record, embedding)
        return record

    async def update_memory(
        self,
        scope: Scope,
        record_id: str,
        *,
        trigger_condition: str | None = None,
        lesson: str | None = None,
    ) -> WisdomRecord | None:
        record = await self._store.get(record_id)
        if record is None or record.scope != scope or record.status != MemoryStatus.ACTIVE:
            return None

        changes: dict[str, object] = {"updated_at": self._clock()}
        if trigger_condition is not None:
            changes["trigger_condition"] = trigger_condition
        if lesson is not None:
            changes["lesson"] = lesson
        updated = record.model_copy(update=changes)

        embedding = None
        if trigger_condition is not None:
            embedding = (await self._embedder.embed([trigger_condition]))[0]
        await self._store.update(updated, embedding)
        return updated

    async def ingest_event(self, event: EventPayload) -> IngestResult:
        if not self._salience.allows_event(event):
            return IngestResult(skipped_reason="salience")
        return await self._ingest_text(event.scope, event_to_text(event))

    async def remember(self, scope: Scope, text: str) -> IngestResult:
        if not self._salience.allows_text(text):
            return IngestResult(skipped_reason="salience")
        return await self._ingest_text(scope, text)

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
        ranked = score_records(records, rrf_scores, now=now, config=self._ranking)[:limit]

        hits: list[RecallHit] = []
        for record_id, score in ranked:
            in_vector = record_id in vector_ids
            in_lexical = record_id in lexical_ids
            source: Literal["vector", "lexical", "hybrid"] = (
                "hybrid" if in_vector and in_lexical else "vector" if in_vector else "lexical"
            )
            hits.append(RecallHit(record=records[record_id], score=score, source=source))
        return hits

    async def _ingest_text(self, scope: Scope, text: str) -> IngestResult:
        extracted = await extract_candidates(self._llm, text)
        candidates = [c for c in extracted if self._salience.allows_candidate(c)]
        if not candidates:
            return IngestResult(skipped_reason="no_candidates")

        embeddings = await self._embedder.embed([c.trigger_condition for c in candidates])
        pending = [
            PendingCandidate(
                index=index,
                candidate=candidate,
                embedding=list(embedding),
                neighbors=await self._find_neighbors(scope, embedding),
            )
            for index, (candidate, embedding) in enumerate(zip(candidates, embeddings, strict=True))
        ]

        to_reconcile = [item for item in pending if item.neighbors]
        decisions: dict[int, ReconciliationDecision] = {}
        if to_reconcile:
            decisions = await decide_actions(self._llm, to_reconcile)

        result = IngestResult()
        now = self._clock()
        for item in pending:
            decision = validate_decision(decisions.get(item.index), item)
            await self._apply(scope, item, decision, now, result)
        return result

    async def _find_neighbors(
        self, scope: Scope, embedding: list[float]
    ) -> list[tuple[WisdomRecord, float]]:
        config = self._reconciliation
        now = self._clock()
        hits = await self._store.vector_search(scope, embedding, config.top_k)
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
    ) -> None:
        if decision.action == ReconciliationAction.ADD:
            record = _new_record(scope, item.candidate, now)
            await self._store.add(record, item.embedding)
            result.added.append(record.id)
            return

        target = await self._store.get(decision.target_id or "")
        if target is None:
            return

        if decision.action == ReconciliationAction.UPDATE:
            updated = _reinforce(target, now).model_copy(
                update={
                    "trigger_condition": item.candidate.trigger_condition,
                    "lesson": item.candidate.lesson,
                    "salience": max(target.salience, item.candidate.salience),
                }
            )
            await self._store.update(updated, item.embedding)
            result.updated.append(target.id)
        elif decision.action == ReconciliationAction.SUPERSEDE:
            record = _new_record(scope, item.candidate, now)
            await self._store.add(record, item.embedding)
            superseded = target.model_copy(
                update={
                    "status": MemoryStatus.SUPERSEDED,
                    "superseded_by": record.id,
                    "updated_at": now,
                }
            )
            await self._store.update(superseded)
            result.added.append(record.id)
            result.superseded.append(target.id)
        elif decision.action == ReconciliationAction.NOOP:
            await self._store.update(_reinforce(target, now))
            result.unchanged.append(target.id)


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


def _new_record(scope: Scope, candidate: WisdomCandidate, now: datetime) -> WisdomRecord:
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
        salience=candidate.salience,
        horizon=horizon,
        created_at=now,
        updated_at=now,
        expires_at=expires_at,
    )


def _reinforce(record: WisdomRecord, now: datetime) -> WisdomRecord:
    return record.model_copy(
        update={
            "reinforcement_count": record.reinforcement_count + 1,
            "last_reinforced_at": now,
            "updated_at": now,
        }
    )
