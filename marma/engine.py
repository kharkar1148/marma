import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field

from marma import maintenance
from marma.maintenance import ConsolidationReport, MaintenanceConfig
from marma.models import (
    EventPayload,
    ExplicitMemory,
    Horizon,
    MemoryLink,
    MemoryLinkType,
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
from marma.tags import ALLOWED_TAGS

logger = logging.getLogger(__name__)

MAX_MEMORY_CHARS = 500
MAX_TAGS_PER_MEMORY = 4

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
        record = _new_record(scope, candidate, self._clock())
        embedding = (await self._embedder.embed([candidate.trigger_condition]))[0]
        await self._store.add(record, embedding)
        if generalize and enriched is not None and enriched.generic is not None:
            generic = enriched.generic.model_copy(
                update={
                    "tags": _choose_tags(enriched.generic.tags, allowed),
                    "salience": max(enriched.generic.salience, candidate.salience),
                }
            )
            await self._reconcile_generic(scope, generic, record.id)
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
            ids.append(record.id)
        return ids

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
        ranked = score_records(records, rrf_scores, now=now, config=self._ranking)
        ranked = [
            (record_id, score * (0.93 if records[record_id].abstraction_level == 1 else 1.0))
            for record_id, score in ranked
        ]
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        ranked = ranked[:limit]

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
        resolved_ids: dict[int, str] = {}
        for item in pending:
            if item.abstraction_level != 0:
                continue
            decision = validate_decision(decisions.get(item.index), item)
            record_id = await self._apply(scope, item, decision, now, result)
            if record_id is not None:
                resolved_ids[item.index] = record_id
        for item in pending:
            if item.abstraction_level != 1:
                continue
            specific_id = resolved_ids.get(generic_parent[item.index])
            if specific_id is None:
                continue
            decision = validate_decision(decisions.get(item.index), item)
            await self._apply(scope, item, decision, now, result, supported_by=specific_id)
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
    ) -> str | None:
        if decision.action == ReconciliationAction.ADD:
            record = _new_record(
                scope,
                item.candidate,
                now,
                abstraction_level=item.abstraction_level,
                supported_by=supported_by,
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
                update={"links": _add_support_link(target.links, supported_by)}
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
