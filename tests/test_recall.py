from datetime import UTC, datetime, timedelta

from marma.engine import MarmaEngine
from marma.models import MemoryStatus, Scope, WisdomRecord
from marma.stores.memory import InMemoryStore
from tests.fakes import FakeEmbedder, FakeLLM

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = Scope(tenant_id="t1", app_id="app-a")
OTHER_SCOPE = Scope(tenant_id="t1", app_id="app-b")
QUERY = "staging migration"
QUERY_VECTOR = [1.0, 0.0, 0.0]


def make_engine(store: InMemoryStore) -> MarmaEngine:
    embedder = FakeEmbedder({QUERY: QUERY_VECTOR})
    return MarmaEngine(store=store, llm=FakeLLM(), embedder=embedder, clock=lambda: NOW)


async def add(
    store: InMemoryStore,
    *,
    trigger: str,
    lesson: str,
    embedding: list[float],
    scope: Scope = SCOPE,
    expires_at: datetime | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
) -> WisdomRecord:
    record = WisdomRecord(
        scope=scope,
        trigger_condition=trigger,
        lesson=lesson,
        salience=0.6,
        status=status,
        created_at=NOW,
        updated_at=NOW,
        expires_at=expires_at,
    )
    await store.add(record, embedding)
    return record


async def test_empty_query_returns_nothing() -> None:
    store = InMemoryStore()
    await add(store, trigger="deploy fails", lesson="x", embedding=QUERY_VECTOR)
    assert await make_engine(store).recall(SCOPE, "   ") == []


async def test_relevant_record_ranks_first_with_hybrid_source() -> None:
    store = InMemoryStore()
    relevant = await add(
        store,
        trigger="deploy fails on staging",
        lesson="run migrations first",
        embedding=[0.9, 0.1, 0.0],
    )
    await add(store, trigger="unrelated", lesson="nothing", embedding=[0.0, 1.0, 0.0])

    hits = await make_engine(store).recall(SCOPE, QUERY, limit=5)

    assert hits[0].record.id == relevant.id
    assert hits[0].source == "hybrid"


async def test_vector_only_match_is_labeled_vector() -> None:
    store = InMemoryStore()
    semantic = await add(
        store,
        trigger="rollback on prod",
        lesson="snapshot first",
        embedding=[0.95, 0.0, 0.3],
    )
    hits = await make_engine(store).recall(SCOPE, QUERY, limit=5)

    match = next(hit for hit in hits if hit.record.id == semantic.id)
    assert match.source == "vector"


async def test_limit_is_respected() -> None:
    store = InMemoryStore()
    for index in range(5):
        await add(
            store,
            trigger=f"staging case {index}",
            lesson="x",
            embedding=[1.0, float(index) / 10, 0.0],
        )
    assert len(await make_engine(store).recall(SCOPE, QUERY, limit=2)) == 2


async def test_expired_records_are_excluded() -> None:
    store = InMemoryStore()
    await add(
        store,
        trigger="deploy fails on staging",
        lesson="stale",
        embedding=QUERY_VECTOR,
        expires_at=NOW - timedelta(seconds=1),
    )
    assert await make_engine(store).recall(SCOPE, QUERY) == []


async def test_superseded_records_are_excluded() -> None:
    store = InMemoryStore()
    await add(
        store,
        trigger="deploy fails on staging",
        lesson="old",
        embedding=QUERY_VECTOR,
        status=MemoryStatus.SUPERSEDED,
    )
    assert await make_engine(store).recall(SCOPE, QUERY) == []


async def test_recall_is_scope_isolated() -> None:
    store = InMemoryStore()
    await add(
        store,
        trigger="deploy fails on staging",
        lesson="other app",
        embedding=QUERY_VECTOR,
        scope=OTHER_SCOPE,
    )
    assert await make_engine(store).recall(SCOPE, QUERY) == []
