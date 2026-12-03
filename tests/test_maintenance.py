from datetime import UTC, datetime, timedelta
from typing import Literal

from marma import maintenance
from marma.engine import MarmaEngine
from marma.maintenance import MaintenanceConfig
from marma.models import (
    Horizon,
    MemoryLink,
    MemoryLinkType,
    MemoryStatus,
    Scope,
    WisdomRecord,
)
from marma.protocols import MemoryStore
from marma.stores.memory import InMemoryStore
from tests.fakes import FakeEmbedder, FakeLLM

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = Scope(tenant_id="t1", app_id="app-a")
OTHER_SCOPE = Scope(tenant_id="t1", app_id="app-b")
CONFIG = MaintenanceConfig()


def make_record(
    *,
    scope: Scope = SCOPE,
    salience: float = 0.5,
    reinforcement_count: int = 0,
    horizon: Horizon = Horizon.LONG_TERM,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    created_at: datetime = NOW,
    updated_at: datetime | None = None,
    expires_at: datetime | None = None,
    trigger: str = "deploy fails",
    abstraction_level: Literal[0, 1] = 0,
    links: list[MemoryLink] | None = None,
) -> WisdomRecord:
    return WisdomRecord(
        scope=scope,
        trigger_condition=trigger,
        lesson="lesson",
        salience=salience,
        reinforcement_count=reinforcement_count,
        horizon=horizon,
        status=status,
        created_at=created_at,
        updated_at=updated_at or created_at,
        expires_at=expires_at,
        abstraction_level=abstraction_level,
        links=links or [],
    )


async def test_expired_short_term_records_are_marked(store: MemoryStore) -> None:
    stale = make_record(horizon=Horizon.SHORT_TERM, expires_at=NOW - timedelta(minutes=1))
    fresh = make_record(horizon=Horizon.SHORT_TERM, expires_at=NOW + timedelta(hours=1))
    await store.add(stale, [1.0, 0.0])
    await store.add(fresh, [0.0, 1.0])

    report = await maintenance.consolidate(store, now=NOW, config=CONFIG, scope=SCOPE)

    assert report.expired == [stale.id]
    retired = await store.get(stale.id)
    assert retired is not None
    assert retired.status == MemoryStatus.EXPIRED
    assert [record.id for record in await store.list_active(SCOPE)] == [fresh.id]


async def test_expiry_is_not_reprocessed(store: MemoryStore) -> None:
    stale = make_record(horizon=Horizon.SHORT_TERM, expires_at=NOW - timedelta(minutes=1))
    await store.add(stale, [1.0, 0.0])
    await maintenance.consolidate(store, now=NOW, config=CONFIG, scope=SCOPE)
    second = await maintenance.consolidate(store, now=NOW, config=CONFIG, scope=SCOPE)
    assert second.expired == []


async def test_near_duplicates_merge_into_stronger_record(store: MemoryStore) -> None:
    strong = make_record(reinforcement_count=2, salience=0.6, trigger="deploy fails")
    weak = make_record(reinforcement_count=0, salience=0.9, trigger="deploy fails again")
    await store.add(strong, [1.0, 0.0])
    await store.add(weak, [1.0, 0.01])

    report = await maintenance.consolidate(store, now=NOW, config=CONFIG, scope=SCOPE)

    assert report.merged == [weak.id]
    survivor = await store.get(strong.id)
    assert survivor is not None
    assert survivor.status == MemoryStatus.ACTIVE
    assert survivor.reinforcement_count == 2 + 1 + 0
    assert survivor.salience == 0.9
    retired = await store.get(weak.id)
    assert retired is not None
    assert retired.status == MemoryStatus.SUPERSEDED
    assert any(
        link.type == MemoryLinkType.SUPERSEDED_BY and link.memory_id == strong.id
        for link in retired.links
    )


async def test_different_horizons_are_not_merged(store: MemoryStore) -> None:
    long_term = make_record(trigger="deploy fails")
    short_term = make_record(
        trigger="deploy fails",
        horizon=Horizon.SHORT_TERM,
        expires_at=NOW + timedelta(days=1),
    )
    await store.add(long_term, [1.0, 0.0])
    await store.add(short_term, [1.0, 0.0])

    report = await maintenance.consolidate(store, now=NOW, config=CONFIG, scope=SCOPE)
    assert report.merged == []


async def test_different_abstraction_levels_are_not_merged(store: MemoryStore) -> None:
    specific = make_record(trigger="managing a subscription")
    generic = make_record(trigger="managing a subscription", abstraction_level=1)
    await store.add(specific, [1.0, 0.0])
    await store.add(generic, [1.0, 0.0])

    report = await maintenance.consolidate(store, now=NOW, config=CONFIG, scope=SCOPE)

    assert report.merged == []
    assert len(await store.list_active(SCOPE)) == 2


async def test_merging_specific_memories_repoints_generic_support_link(store: MemoryStore) -> None:
    survivor = make_record(reinforcement_count=3, trigger="subscription renewal")
    duplicate = make_record(trigger="subscription renewals")
    generic = make_record(
        abstraction_level=1,
        trigger="auto-renewing subscriptions",
        links=[MemoryLink(type=MemoryLinkType.SUPPORTED_BY, memory_id=duplicate.id)],
    )
    await store.add(survivor, [1.0, 0.0])
    await store.add(duplicate, [1.0, 0.01])
    await store.add(generic, [0.0, 1.0])

    await maintenance.consolidate(store, now=NOW, config=CONFIG, scope=SCOPE)

    updated_generic = await store.get(generic.id)
    assert updated_generic is not None
    assert updated_generic.links == [
        MemoryLink(type=MemoryLinkType.SUPPORTED_BY, memory_id=survivor.id)
    ]


async def test_dissimilar_records_are_not_merged(store: MemoryStore) -> None:
    await store.add(make_record(trigger="a"), [1.0, 0.0])
    await store.add(make_record(trigger="b"), [0.0, 1.0])

    report = await maintenance.consolidate(store, now=NOW, config=CONFIG, scope=SCOPE)
    assert report.merged == []
    assert len(await store.list_active(SCOPE)) == 2


async def test_merge_keeps_latest_expiry(store: MemoryStore) -> None:
    short = make_record(
        horizon=Horizon.SHORT_TERM,
        expires_at=NOW + timedelta(days=1),
        reinforcement_count=3,
    )
    other_short = make_record(
        horizon=Horizon.SHORT_TERM,
        expires_at=NOW + timedelta(days=5),
    )
    await store.add(short, [1.0, 0.0])
    await store.add(other_short, [1.0, 0.0])

    await maintenance.consolidate(store, now=NOW, config=CONFIG, scope=SCOPE)
    survivor = await store.get(short.id)
    assert survivor is not None
    assert survivor.expires_at == NOW + timedelta(days=5)


async def test_stale_unreinforced_records_decay(store: MemoryStore) -> None:
    stale = make_record(
        salience=0.8,
        created_at=NOW - timedelta(days=90),
        trigger="stale rule",
    )
    reinforced = make_record(
        salience=0.8,
        created_at=NOW - timedelta(days=90),
        reinforcement_count=1,
        trigger="reinforced rule",
    )
    recent = make_record(salience=0.8, created_at=NOW - timedelta(days=5), trigger="recent")
    await store.add(stale, [1.0, 0.0])
    await store.add(reinforced, [0.0, 1.0])
    await store.add(recent, [0.7, 0.7])

    report = await maintenance.consolidate(store, now=NOW, config=CONFIG, scope=SCOPE)

    assert report.decayed == [stale.id]
    decayed = await store.get(stale.id)
    assert decayed is not None
    assert decayed.salience == 0.8 * CONFIG.decay_factor
    untouched = await store.get(reinforced.id)
    assert untouched is not None
    assert untouched.salience == 0.8


async def test_prune_deletes_old_retired_records_only(store: MemoryStore) -> None:
    old_expired = make_record(
        status=MemoryStatus.EXPIRED,
        updated_at=NOW - timedelta(days=31),
        trigger="old expired",
    )
    old_superseded = make_record(
        status=MemoryStatus.SUPERSEDED,
        updated_at=NOW - timedelta(days=31),
        trigger="old superseded",
    )
    recent_expired = make_record(
        status=MemoryStatus.EXPIRED,
        updated_at=NOW - timedelta(days=1),
        trigger="recent expired",
    )
    old_active = make_record(updated_at=NOW - timedelta(days=365), trigger="old active")
    for record, vector in (
        (old_expired, [1.0, 0.0]),
        (old_superseded, [0.0, 1.0]),
        (recent_expired, [1.0, 1.0]),
        (old_active, [0.5, 0.5]),
    ):
        await store.add(record, vector)

    deleted = await maintenance.prune(store, now=NOW, config=CONFIG, scope=SCOPE)

    assert deleted == 2
    assert await store.get(old_expired.id) is None
    assert await store.get(old_superseded.id) is None
    assert await store.get(recent_expired.id) is not None
    assert await store.get(old_active.id) is not None


async def test_consolidate_respects_scope(store: MemoryStore) -> None:
    mine = make_record(horizon=Horizon.SHORT_TERM, expires_at=NOW - timedelta(minutes=1))
    theirs = make_record(
        scope=OTHER_SCOPE,
        horizon=Horizon.SHORT_TERM,
        expires_at=NOW - timedelta(minutes=1),
    )
    await store.add(mine, [1.0, 0.0])
    await store.add(theirs, [0.0, 1.0])

    report = await maintenance.consolidate(store, now=NOW, config=CONFIG, scope=SCOPE)

    assert report.expired == [mine.id]
    other = await store.get(theirs.id)
    assert other is not None
    assert other.status == MemoryStatus.ACTIVE


async def test_engine_consolidate_and_prune_use_engine_clock() -> None:
    store = InMemoryStore()
    stale = make_record(horizon=Horizon.SHORT_TERM, expires_at=NOW - timedelta(minutes=1))
    await store.add(stale, [1.0, 0.0])
    engine = MarmaEngine(
        store=store,
        llm=FakeLLM(),
        embedder=FakeEmbedder({}),
        clock=lambda: NOW,
    )

    report = await engine.consolidate(SCOPE)
    assert report.expired == [stale.id]
    assert await engine.prune(SCOPE) == 0
