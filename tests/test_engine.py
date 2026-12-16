from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import BaseModel

from marma.engine import MAX_MEMORY_CHARS, MarmaEngine
from marma.models import (
    EventPayload,
    ExplicitMemory,
    Horizon,
    MemoryLinkType,
    MemoryStatus,
    Scope,
    WisdomCandidate,
    WisdomRecord,
)
from marma.reconciliation import (
    ExtractionCandidate,
    ExtractionResult,
    ReconciliationAction,
    ReconciliationDecision,
    ReconciliationPlan,
)
from marma.stores.memory import InMemoryStore
from tests.fakes import FakeEmbedder, FakeLLM

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = Scope(tenant_id="t1", app_id="app-a")
OTHER_SCOPE = Scope(tenant_id="t1", app_id="app-b")
TRIGGER = "deploy fails on staging"
LONG_TEXT = "The staging deploy failed again after the migration step ran."


def candidate(
    *,
    trigger: str = TRIGGER,
    lesson: str = "run migrations before deploying",
    salience: float = 0.8,
    ttl_seconds: int | None = None,
) -> WisdomCandidate:
    return WisdomCandidate(
        trigger_condition=trigger,
        lesson=lesson,
        salience=salience,
        ttl_seconds=ttl_seconds,
    )


def extraction(*items: WisdomCandidate) -> ExtractionResult:
    return ExtractionResult(
        candidates=[ExtractionCandidate(specific=item, generic=None) for item in items]
    )


def decision(action: ReconciliationAction, target_id: str | None = None) -> ReconciliationPlan:
    return ReconciliationPlan(
        decisions=[ReconciliationDecision(candidate_index=0, action=action, target_id=target_id)]
    )


def make_engine(
    store: InMemoryStore,
    llm: FakeLLM,
    vectors: dict[str, list[float]] | None = None,
) -> MarmaEngine:
    embedder = FakeEmbedder(vectors or {TRIGGER: [1.0, 0.0, 0.0]})
    return MarmaEngine(store=store, llm=llm, embedder=embedder, clock=lambda: NOW)


async def seed(
    store: InMemoryStore,
    *,
    scope: Scope = SCOPE,
    lesson: str = "old lesson",
    embedding: list[float] | None = None,
    expires_at: datetime | None = None,
) -> WisdomRecord:
    record = WisdomRecord(
        scope=scope,
        trigger_condition=TRIGGER,
        lesson=lesson,
        salience=0.5,
        created_at=NOW,
        updated_at=NOW,
        expires_at=expires_at,
    )
    await store.add(record, embedding or [1.0, 0.0, 0.0])
    return record


async def test_ignored_event_type_skips_without_llm_call() -> None:
    llm = FakeLLM(candidates=extraction(candidate()))
    engine = make_engine(InMemoryStore(), llm)
    event = EventPayload(scope=SCOPE, event_type="heartbeat", data={"msg": LONG_TEXT})
    result = await engine.ingest_event(event)
    assert result.skipped_reason == "salience"
    assert llm.calls == []


async def test_short_text_skips_without_llm_call() -> None:
    llm = FakeLLM(candidates=extraction(candidate()))
    engine = make_engine(InMemoryStore(), llm)
    result = await engine.remember(SCOPE, "ok")
    assert result.skipped_reason == "salience"
    assert llm.calls == []


async def test_no_candidates_is_reported() -> None:
    llm = FakeLLM(candidates=extraction())
    result = await make_engine(InMemoryStore(), llm).remember(SCOPE, LONG_TEXT)
    assert result.skipped_reason == "no_candidates"


async def test_low_salience_candidates_are_dropped() -> None:
    store = InMemoryStore()
    llm = FakeLLM(candidates=extraction(candidate(salience=0.1)))
    result = await make_engine(store, llm).remember(SCOPE, LONG_TEXT)
    assert result.skipped_reason == "no_candidates"
    assert await store.list_active(SCOPE) == []


async def test_add_when_store_is_empty() -> None:
    store = InMemoryStore()
    llm = FakeLLM(candidates=extraction(candidate()))
    result = await make_engine(store, llm).remember(SCOPE, LONG_TEXT)

    assert len(result.added) == 1
    records = await store.list_active(SCOPE)
    assert [record.id for record in records] == result.added
    assert records[0].horizon == Horizon.LONG_TERM
    assert llm.calls == [ExtractionResult]


async def test_remember_adds_supported_generic_without_an_extra_extraction_call() -> None:
    specific = candidate(trigger="buying a BahnCard 25", lesson="cancel renewal after purchase")
    generic = candidate(
        trigger="buying an auto-renewing subscription",
        lesson="turn off renewal after purchase when paid access continues",
        salience=0.1,
    )
    llm = FakeLLM(
        candidates=ExtractionResult(
            candidates=[ExtractionCandidate(specific=specific, generic=generic)]
        )
    )
    store = InMemoryStore()
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=FakeEmbedder(
            {
                specific.trigger_condition: [0.0, 1.0, 0.0],
                generic.trigger_condition: [1.0, 0.0, 0.0],
            }
        ),
        clock=lambda: NOW,
    )

    result = await engine.remember(SCOPE, LONG_TEXT)

    assert len(result.added) == 2
    assert llm.calls == [ExtractionResult]
    records = [await store.get(record_id) for record_id in result.added]
    specific_record = next(
        record for record in records if record is not None and record.abstraction_level == 0
    )
    generic_record = next(
        record for record in records if record is not None and record.abstraction_level == 1
    )
    assert generic_record is not None
    assert any(
        link.type == MemoryLinkType.SUPPORTED_BY and link.memory_id == specific_record.id
        for link in generic_record.links
    )
    assert generic_record.salience == specific_record.salience


async def test_specific_anchor_survives_generalized_extraction_and_recall() -> None:
    source = "I bought a BahnCard 25 subscription that renews automatically."
    specific = candidate(
        trigger="After subscribing to an auto-renewing service",
        lesson="Cancel the subscription immediately.",
    )
    generic = candidate(
        trigger="Managing auto-renewing subscriptions",
        lesson="Turn off renewal when you do not intend to continue.",
    )
    llm = FakeLLM(
        candidates=ExtractionResult(
            candidates=[
                ExtractionCandidate(
                    specific=specific,
                    specific_anchors=["BahnCard 25"],
                    generic=generic,
                )
            ]
        )
    )
    anchored_trigger = "After subscribing to an auto-renewing service (BahnCard 25)"
    anchored_lesson = "Cancel the subscription immediately. (for BahnCard 25)"
    store = InMemoryStore()
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=FakeEmbedder(
            {
                anchored_trigger: [1.0, 0.0, 0.0],
                generic.trigger_condition: [0.0, 1.0, 0.0],
                "what should I do after buying BahnCard 25": [1.0, 0.0, 0.0],
            }
        ),
        clock=lambda: NOW,
    )

    result = await engine.remember(SCOPE, source)
    stored_records = [await store.get(record_id) for record_id in result.added]
    specific_record = next(
        record for record in stored_records if record is not None and record.abstraction_level == 0
    )
    specific_id = specific_record.id
    assert specific_record is not None
    assert specific_record.trigger_condition == anchored_trigger
    assert specific_record.lesson == anchored_lesson

    hits = await engine.recall(SCOPE, "what should I do after buying BahnCard 25")
    assert specific_id in [hit.record.id for hit in hits]


async def test_generic_reconciliation_only_matches_same_level_and_adds_support_on_noop() -> None:
    store = InMemoryStore()
    existing_generic = await seed(
        store,
        lesson="disable subscription auto-renewal",
        embedding=[1.0, 0.0, 0.0],
    )
    existing_generic = existing_generic.model_copy(update={"abstraction_level": 1})
    await store.update(existing_generic)
    specific = candidate(trigger="setting up a new service", lesson="check renewal settings")
    generic = candidate(
        trigger="managing auto-renewing subscriptions",
        lesson="disable renewal when doing so preserves paid access",
    )
    llm = FakeLLM(
        candidates=ExtractionResult(
            candidates=[ExtractionCandidate(specific=specific, generic=generic)]
        ),
        plan=ReconciliationPlan(
            decisions=[
                ReconciliationDecision(
                    candidate_index=1,
                    action=ReconciliationAction.NOOP,
                    target_id=existing_generic.id,
                )
            ]
        ),
    )
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=FakeEmbedder(
            {
                specific.trigger_condition: [0.0, 1.0, 0.0],
                generic.trigger_condition: [1.0, 0.0, 0.0],
            }
        ),
        clock=lambda: NOW,
    )

    result = await engine.remember(SCOPE, LONG_TEXT)

    assert len(result.added) == 1
    assert result.unchanged == [existing_generic.id]
    updated_generic = await store.get(existing_generic.id)
    assert updated_generic is not None
    assert updated_generic.reinforcement_count == 1
    specific_record = await store.get(result.added[0])
    assert specific_record is not None
    assert any(
        link.type == MemoryLinkType.SUPPORTED_BY and link.memory_id == specific_record.id
        for link in updated_generic.links
    )


async def test_batch_reconciliation_links_generic_to_resolved_specific_target() -> None:
    store = InMemoryStore()
    specific_existing = await seed(store, embedding=[1.0, 0.0, 0.0])
    generic_existing = await seed(store, embedding=[0.0, 1.0, 0.0])
    generic_existing = generic_existing.model_copy(update={"abstraction_level": 1})
    await store.update(generic_existing)
    specific = candidate()
    generic = candidate(
        trigger="managing auto-renewing subscriptions",
        lesson="disable renewal when paid access continues",
    )
    llm = FakeLLM(
        candidates=ExtractionResult(
            candidates=[ExtractionCandidate(specific=specific, generic=generic)]
        ),
        plan=ReconciliationPlan(
            decisions=[
                ReconciliationDecision(
                    candidate_index=0,
                    action=ReconciliationAction.UPDATE,
                    target_id=specific_existing.id,
                ),
                ReconciliationDecision(
                    candidate_index=1,
                    action=ReconciliationAction.NOOP,
                    target_id=generic_existing.id,
                ),
            ]
        ),
    )
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=FakeEmbedder(
            {
                specific.trigger_condition: [1.0, 0.0, 0.0],
                generic.trigger_condition: [0.0, 1.0, 0.0],
            }
        ),
        clock=lambda: NOW,
    )

    result = await engine.remember(SCOPE, LONG_TEXT)

    assert result.updated == [specific_existing.id]
    assert result.unchanged == [generic_existing.id]
    assert llm.calls == [ExtractionResult, ReconciliationPlan]
    resolved_generic = await store.get(generic_existing.id)
    assert resolved_generic is not None
    assert any(
        link.type == MemoryLinkType.SUPPORTED_BY and link.memory_id == specific_existing.id
        for link in resolved_generic.links
    )


async def test_update_refines_existing_record() -> None:
    store = InMemoryStore()
    existing = await seed(store)
    llm = FakeLLM(
        candidates=extraction(candidate(lesson="run migrations first")),
        plan=decision(ReconciliationAction.UPDATE, existing.id),
    )
    result = await make_engine(store, llm).remember(SCOPE, LONG_TEXT)

    assert result.updated == [existing.id]
    updated = await store.get(existing.id)
    assert updated is not None
    assert updated.lesson == "run migrations first"
    assert updated.reinforcement_count == 1
    assert updated.last_reinforced_at == NOW
    assert updated.status == MemoryStatus.ACTIVE


async def test_supersede_retires_old_record_and_adds_new() -> None:
    store = InMemoryStore()
    old = await seed(store)
    llm = FakeLLM(
        candidates=extraction(candidate(lesson="skip the migration entirely")),
        plan=decision(ReconciliationAction.SUPERSEDE, old.id),
    )
    result = await make_engine(store, llm).remember(SCOPE, LONG_TEXT)

    assert result.superseded == [old.id]
    assert len(result.added) == 1
    retired = await store.get(old.id)
    assert retired is not None
    assert retired.status == MemoryStatus.SUPERSEDED
    assert any(
        link.type == MemoryLinkType.SUPERSEDED_BY and link.memory_id == result.added[0]
        for link in retired.links
    )
    active = await store.list_active(SCOPE)
    assert [record.id for record in active] == result.added


async def test_noop_reinforces_target_without_changing_content() -> None:
    store = InMemoryStore()
    existing = await seed(store)
    llm = FakeLLM(
        candidates=extraction(candidate()),
        plan=decision(ReconciliationAction.NOOP, existing.id),
    )
    result = await make_engine(store, llm).remember(SCOPE, LONG_TEXT)

    assert result.unchanged == [existing.id]
    assert result.added == []
    record = await store.get(existing.id)
    assert record is not None
    assert record.lesson == "old lesson"
    assert record.reinforcement_count == 1


async def test_unknown_target_falls_back_to_add() -> None:
    store = InMemoryStore()
    await seed(store)
    llm = FakeLLM(
        candidates=extraction(candidate()),
        plan=decision(ReconciliationAction.UPDATE, "not-a-real-id"),
    )
    result = await make_engine(store, llm).remember(SCOPE, LONG_TEXT)

    assert result.updated == []
    assert len(result.added) == 1


async def test_ttl_creates_short_term_record_with_expiry() -> None:
    store = InMemoryStore()
    llm = FakeLLM(candidates=extraction(candidate(ttl_seconds=3600)))
    result = await make_engine(store, llm).remember(SCOPE, LONG_TEXT)

    record = await store.get(result.added[0])
    assert record is not None
    assert record.horizon == Horizon.SHORT_TERM
    assert record.expires_at == NOW + timedelta(hours=1)


async def test_missing_ttl_creates_long_term_record_without_expiry() -> None:
    store = InMemoryStore()
    llm = FakeLLM(candidates=extraction(candidate()))
    result = await make_engine(store, llm).remember(SCOPE, LONG_TEXT)

    record = await store.get(result.added[0])
    assert record is not None
    assert record.horizon == Horizon.LONG_TERM
    assert record.expires_at is None


async def test_expired_record_is_not_a_reconciliation_neighbor() -> None:
    store = InMemoryStore()
    await seed(store, expires_at=NOW - timedelta(minutes=1))
    llm = FakeLLM(candidates=extraction(candidate()))
    result = await make_engine(store, llm).remember(SCOPE, LONG_TEXT)

    assert len(result.added) == 1
    assert llm.calls == [ExtractionResult]


async def test_other_scope_is_not_a_reconciliation_neighbor() -> None:
    store = InMemoryStore()
    await seed(store, scope=OTHER_SCOPE)
    llm = FakeLLM(candidates=extraction(candidate()))
    result = await make_engine(store, llm).remember(SCOPE, LONG_TEXT)

    assert len(result.added) == 1
    assert llm.calls == [ExtractionResult]


async def test_ingest_event_flows_through_extraction() -> None:
    store = InMemoryStore()
    llm = FakeLLM(candidates=extraction(candidate()))
    event = EventPayload(
        scope=SCOPE,
        event_type="deploy_failed",
        data={"env": "staging", "step": "migrate", "exit_code": 1},
    )
    result = await make_engine(store, llm).ingest_event(event)

    assert len(result.added) == 1
    user_message = llm.messages[0][1]["content"]
    assert "deploy_failed" in user_message
    assert "env=staging" in user_message


async def test_list_memories_returns_active_records_for_scope() -> None:
    store = InMemoryStore()
    mine = await seed(store, lesson="mine")
    await seed(store, scope=OTHER_SCOPE, lesson="theirs")
    engine = make_engine(store, FakeLLM())

    records = await engine.list_memories(SCOPE)

    assert [record.id for record in records] == [mine.id]


async def test_list_memories_skips_expired_records() -> None:
    store = InMemoryStore()
    await seed(store, expires_at=NOW - timedelta(seconds=1))
    engine = make_engine(store, FakeLLM())

    assert await engine.list_memories(SCOPE) == []


async def test_forget_deletes_only_records_owned_by_scope() -> None:
    store = InMemoryStore()
    mine = await seed(store)
    theirs = await seed(store, scope=OTHER_SCOPE)
    engine = make_engine(store, FakeLLM())

    deleted = await engine.forget(SCOPE, [mine.id, theirs.id])

    assert deleted == 1
    assert await store.get(mine.id) is None
    assert await store.get(theirs.id) is not None


async def test_update_memory_changes_text_and_reembeds_trigger() -> None:
    store = InMemoryStore()
    record = await seed(store)
    embedder = FakeEmbedder({TRIGGER: [1.0, 0.0, 0.0], "new trigger": [0.0, 1.0, 0.0]})
    engine = MarmaEngine(store=store, llm=FakeLLM(), embedder=embedder, clock=lambda: NOW)

    updated = await engine.update_memory(
        SCOPE, record.id, trigger_condition="new trigger", lesson="new lesson"
    )

    assert updated is not None
    stored = await store.get(record.id)
    assert stored is not None
    assert stored.trigger_condition == "new trigger"
    assert stored.lesson == "new lesson"
    candidates = await store.vector_search(SCOPE, [0.0, 1.0, 0.0], 1)
    assert candidates[0][0].id == record.id


async def test_update_memory_keeps_unchanged_fields() -> None:
    store = InMemoryStore()
    record = await seed(store, lesson="old lesson")
    engine = make_engine(store, FakeLLM())

    await engine.update_memory(SCOPE, record.id, lesson="edited lesson")

    stored = await store.get(record.id)
    assert stored is not None
    assert stored.trigger_condition == TRIGGER
    assert stored.lesson == "edited lesson"


async def test_update_memory_ignores_other_scopes() -> None:
    store = InMemoryStore()
    record = await seed(store, scope=OTHER_SCOPE, lesson="theirs")
    engine = make_engine(store, FakeLLM())

    result = await engine.update_memory(SCOPE, record.id, lesson="hijacked")

    assert result is None
    stored = await store.get(record.id)
    assert stored is not None
    assert stored.lesson == "theirs"


class BrokenLLM:
    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
        max_completion_tokens: int | None = None,
    ) -> T:
        raise RuntimeError("LLM unavailable")


async def test_store_memory_uses_llm_to_enrich_trigger_and_tags() -> None:
    store = InMemoryStore()
    llm = FakeLLM(
        explicit=ExplicitMemory(
            trigger_condition="planning a month of spending",
            lesson="Keep dining out under 150 a month",
            tags=["budget", "expenses"],
            generic=None,
        )
    )
    embedder = FakeEmbedder({"planning a month of spending": [1.0, 0.0, 0.0]})
    engine = MarmaEngine(store=store, llm=llm, embedder=embedder, clock=lambda: NOW)

    record = await engine.store_memory(SCOPE, "Keep dining out under 150")

    assert llm.calls == [ExplicitMemory]
    stored = await store.get(record.id)
    assert stored is not None
    assert stored.trigger_condition == "planning a month of spending"
    assert stored.lesson == "Keep dining out under 150 a month"
    assert stored.tags == ["budget", "expenses"]
    assert stored.salience == 1.0
    assert stored.scope == SCOPE


async def test_store_memory_generalize_opt_in_stores_linked_generic_in_same_llm_call() -> None:
    specific_trigger = "managing a BahnCard 25"
    generic_trigger = "managing auto-renewing subscriptions"
    llm = FakeLLM(
        explicit=ExplicitMemory(
            trigger_condition=specific_trigger,
            lesson="turn off renewal after purchase",
            generic=WisdomCandidate(
                trigger_condition=generic_trigger,
                lesson="turn off renewal when paid access continues",
                salience=0.8,
            ),
        )
    )
    store = InMemoryStore()
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=FakeEmbedder(
            {
                specific_trigger: [0.0, 1.0, 0.0],
                generic_trigger: [1.0, 0.0, 0.0],
            }
        ),
        clock=lambda: NOW,
    )

    record = await engine.store_memory(SCOPE, "Cancel BahnCard renewal", generalize=True)

    assert llm.calls == [ExplicitMemory]
    assert record.abstraction_level == 0
    generic_records = [
        item for item in await store.list_active(SCOPE) if item.abstraction_level == 1
    ]
    assert len(generic_records) == 1
    assert any(
        link.type == MemoryLinkType.SUPPORTED_BY and link.memory_id == record.id
        for link in generic_records[0].links
    )


async def test_store_memory_keeps_short_text_when_llm_fails() -> None:
    store = InMemoryStore()
    embedder = FakeEmbedder({"ok": [1.0, 0.0, 0.0]})
    engine = MarmaEngine(store=store, llm=BrokenLLM(), embedder=embedder, clock=lambda: NOW)

    record = await engine.store_memory(SCOPE, "ok")

    assert record.lesson == "ok"
    assert record.trigger_condition == "ok"
    assert record.tags == []


async def test_store_memory_rejects_text_over_limit_before_calling_llm() -> None:
    llm = FakeLLM()
    engine = MarmaEngine(
        store=InMemoryStore(), llm=llm, embedder=FakeEmbedder({}), clock=lambda: NOW
    )

    with pytest.raises(ValueError):
        await engine.store_memory(SCOPE, "x" * (MAX_MEMORY_CHARS + 1))

    assert llm.calls == []


async def test_store_memory_caps_tags_per_memory() -> None:
    text = "Keep dining out under 150"
    llm = FakeLLM(
        explicit=ExplicitMemory(
            trigger_condition="budgeting",
            lesson=text,
            tags=["budget", "savings", "expenses", "travel", "home", "work"],
            generic=None,
        )
    )
    engine = MarmaEngine(
        store=InMemoryStore(),
        llm=llm,
        embedder=FakeEmbedder({"budgeting": [1.0, 0.0, 0.0]}),
        clock=lambda: NOW,
    )

    record = await engine.store_memory(SCOPE, text)

    assert record.tags == ["budget", "savings", "expenses", "travel"]


async def test_store_memory_uses_bundled_allowlist_by_default() -> None:
    text = "Keep dining out under 150"
    llm = FakeLLM(
        explicit=ExplicitMemory(
            trigger_condition="budgeting",
            lesson=text,
            tags=["budget", "brand-new"],
            generic=None,
        )
    )
    engine = MarmaEngine(
        store=InMemoryStore(),
        llm=llm,
        embedder=FakeEmbedder({"budgeting": [1.0, 0.0, 0.0]}),
        clock=lambda: NOW,
    )

    record = await engine.store_memory(SCOPE, text)

    assert record.tags == ["budget"]


async def test_store_memory_restricts_tags_to_allowlist() -> None:
    text = "Keep dining out under 150"
    llm = FakeLLM(
        explicit=ExplicitMemory(
            trigger_condition="budgeting",
            lesson=text,
            tags=["budget", "made-up", "TRAVEL", "food"],
            generic=None,
        )
    )
    engine = MarmaEngine(
        store=InMemoryStore(),
        llm=llm,
        embedder=FakeEmbedder({"budgeting": [1.0, 0.0, 0.0]}),
        clock=lambda: NOW,
    )

    record = await engine.store_memory(SCOPE, text, allowed_tags=["budget", "travel", "home"])

    assert record.tags == ["budget", "travel"]


async def test_store_memory_uses_allowlist_canonical_spelling() -> None:
    text = "Keep dining out under 150"
    llm = FakeLLM(
        explicit=ExplicitMemory(
            trigger_condition="budgeting", lesson=text, tags=["TRAVEL"], generic=None
        )
    )
    engine = MarmaEngine(
        store=InMemoryStore(),
        llm=llm,
        embedder=FakeEmbedder({"budgeting": [1.0, 0.0, 0.0]}),
        clock=lambda: NOW,
    )

    record = await engine.store_memory(SCOPE, text, allowed_tags=["Travel", "Home"])

    assert record.tags == ["Travel"]


async def test_allowlist_does_not_count_existing_unknown_tags() -> None:
    store = InMemoryStore()
    existing = WisdomRecord(
        scope=SCOPE,
        trigger_condition="old",
        lesson="old",
        tags=["legacy"],
        salience=1.0,
        created_at=NOW,
        updated_at=NOW,
    )
    await store.add(existing, [1.0, 0.0, 0.0])
    text = "Keep dining out under 150"
    llm = FakeLLM(
        explicit=ExplicitMemory(
            trigger_condition="budgeting", lesson=text, tags=["home"], generic=None
        )
    )
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=FakeEmbedder({"budgeting": [1.0, 0.0, 0.0]}),
        clock=lambda: NOW,
    )

    record = await engine.store_memory(SCOPE, text, allowed_tags=["home"])

    assert record.tags == ["home"]


async def test_update_memory_restricts_tags_to_allowlist() -> None:
    store = InMemoryStore()
    text = "Keep dining out under 150"
    engine = MarmaEngine(
        store=store,
        llm=BrokenLLM(),
        embedder=FakeEmbedder({text: [1.0, 0.0, 0.0]}),
        clock=lambda: NOW,
    )
    record = await engine.store_memory(SCOPE, text, tags=["home"])

    updated = await engine.update_memory(
        SCOPE, record.id, tags=["home", "nope"], allowed_tags=["home", "travel"]
    )

    assert updated is not None
    assert updated.tags == ["home"]


async def test_store_memory_cleans_caller_tags() -> None:
    store = InMemoryStore()
    text = "Keep dining out under 150"
    embedder = FakeEmbedder({text: [1.0, 0.0, 0.0]})
    engine = MarmaEngine(store=store, llm=BrokenLLM(), embedder=embedder, clock=lambda: NOW)

    record = await engine.store_memory(SCOPE, text, tags=[" Budget ", "budget", "", "travel"])

    assert record.tags == ["budget", "travel"]


async def test_update_memory_replaces_tags() -> None:
    store = InMemoryStore()
    text = "Keep dining out under 150"
    embedder = FakeEmbedder({text: [1.0, 0.0, 0.0]})
    engine = MarmaEngine(store=store, llm=BrokenLLM(), embedder=embedder, clock=lambda: NOW)
    record = await engine.store_memory(SCOPE, text, tags=["budget"])

    updated = await engine.update_memory(SCOPE, record.id, tags=["savings"])
    assert updated is not None
    assert updated.tags == ["savings"]

    unchanged = await engine.update_memory(SCOPE, record.id, lesson="edited")
    assert unchanged is not None
    assert unchanged.tags == ["savings"]
