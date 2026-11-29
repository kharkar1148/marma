from datetime import UTC, datetime, timedelta

from marma.engine import MarmaEngine
from marma.models import EventPayload, Horizon, MemoryStatus, Scope, WisdomCandidate, WisdomRecord
from marma.reconciliation import (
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
    return ExtractionResult(candidates=list(items))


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
    assert retired.superseded_by == result.added[0]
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
