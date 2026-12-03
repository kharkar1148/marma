from datetime import UTC, datetime

from marma.models import MemoryLink, MemoryLinkType, MemoryStatus, Scope, WisdomRecord
from marma.protocols import MemoryStore

SCOPE = Scope(tenant_id="t1", app_id="app-a")
OTHER_SCOPE = Scope(tenant_id="t1", app_id="app-b")


def make_record(
    trigger: str,
    lesson: str = "lesson",
    scope: Scope = SCOPE,
    status: MemoryStatus = MemoryStatus.ACTIVE,
) -> WisdomRecord:
    now = datetime.now(UTC)
    return WisdomRecord(
        scope=scope,
        trigger_condition=trigger,
        lesson=lesson,
        salience=0.5,
        status=status,
        created_at=now,
        updated_at=now,
    )


async def test_add_and_get(store: MemoryStore) -> None:
    record = make_record("deploy fails")
    await store.add(record, [1.0, 0.0])
    assert await store.get(record.id) == record


async def test_get_missing_returns_none(store: MemoryStore) -> None:
    assert await store.get("missing") is None


async def test_list_active_excludes_superseded(store: MemoryStore) -> None:
    active = make_record("a")
    old = make_record("b", status=MemoryStatus.SUPERSEDED)
    await store.add(active, [1.0, 0.0])
    await store.add(old, [0.0, 1.0])
    assert [r.id for r in await store.list_active(SCOPE)] == [active.id]


async def test_scope_isolation(store: MemoryStore) -> None:
    mine = make_record("a", scope=SCOPE)
    theirs = make_record("b", scope=OTHER_SCOPE)
    await store.add(mine, [1.0, 0.0])
    await store.add(theirs, [1.0, 0.0])
    assert [r.id for r in await store.list_active(SCOPE)] == [mine.id]
    hits = await store.vector_search(SCOPE, [1.0, 0.0], limit=10)
    assert [record.id for record, _ in hits] == [mine.id]
    lexical = await store.text_search(SCOPE, "lesson", limit=10)
    assert [record.id for record, _ in lexical] == [mine.id]


async def test_vector_search_ranks_by_cosine(store: MemoryStore) -> None:
    close = make_record("close")
    far = make_record("far")
    await store.add(close, [1.0, 0.1])
    await store.add(far, [0.0, 1.0])
    hits = await store.vector_search(SCOPE, [1.0, 0.0], limit=2)
    assert [record.id for record, _ in hits] == [close.id, far.id]
    assert hits[0][1] > hits[1][1]


async def test_search_can_filter_abstraction_level(store: MemoryStore) -> None:
    specific = make_record("managing subscriptions")
    generic = make_record("managing subscriptions")
    generic = generic.model_copy(update={"abstraction_level": 1})
    await store.add(specific, [1.0, 0.0])
    await store.add(generic, [1.0, 0.0])

    vector_hits = await store.vector_search(SCOPE, [1.0, 0.0], limit=5, abstraction_level=1)
    text_hits = await store.text_search(SCOPE, "subscriptions", limit=5, abstraction_level=0)

    assert [record.id for record, _ in vector_hits] == [generic.id]
    assert [record.id for record, _ in text_hits] == [specific.id]


async def test_text_search_matches_tokens(store: MemoryStore) -> None:
    match = make_record("deploy fails on staging", lesson="check the schema")
    other = make_record("unrelated thing", lesson="nothing")
    await store.add(match, [1.0, 0.0])
    await store.add(other, [0.0, 1.0])
    hits = await store.text_search(SCOPE, "staging schema", limit=5)
    assert [record.id for record, _ in hits] == [match.id]


async def test_text_search_handles_punctuation(store: MemoryStore) -> None:
    record = make_record("deploy fails", lesson="check the schema")
    await store.add(record, [1.0, 0.0])
    hits = await store.text_search(SCOPE, 'schema" OR (x', limit=5)
    assert [hit.id for hit, _ in hits] == [record.id]


async def test_update_changes_status(store: MemoryStore) -> None:
    record = make_record("a")
    await store.add(record, [1.0, 0.0])
    superseded = record.model_copy(update={"status": MemoryStatus.SUPERSEDED})
    await store.update(superseded)
    assert await store.list_active(SCOPE) == []
    assert await store.vector_search(SCOPE, [1.0, 0.0], limit=5) == []


async def test_update_keeps_embedding_when_not_given(store: MemoryStore) -> None:
    record = make_record("a")
    await store.add(record, [1.0, 0.0])
    await store.update(record.model_copy(update={"lesson": "changed"}))
    hits = await store.vector_search(SCOPE, [1.0, 0.0], limit=1)
    assert hits[0][0].lesson == "changed"
    assert hits[0][1] > 0.99


async def test_update_replaces_embedding_when_given(store: MemoryStore) -> None:
    record = make_record("a")
    await store.add(record, [1.0, 0.0])
    await store.update(record, [0.0, 1.0])
    hits = await store.vector_search(SCOPE, [0.0, 1.0], limit=1)
    assert hits[0][1] > 0.99


async def test_scan_filters_by_status_and_scope(store: MemoryStore) -> None:
    active = make_record("a", scope=SCOPE)
    retired = make_record("b", scope=SCOPE, status=MemoryStatus.EXPIRED)
    other = make_record("c", scope=OTHER_SCOPE)
    await store.add(active, [1.0, 0.0])
    await store.add(retired, [0.0, 1.0])
    await store.add(other, [1.0, 1.0])

    scoped = await store.scan(SCOPE, [MemoryStatus.ACTIVE])
    assert [record.id for record, _ in scoped] == [active.id]
    assert scoped[0][1] == [1.0, 0.0]

    everywhere = await store.scan(None, [MemoryStatus.ACTIVE, MemoryStatus.EXPIRED])
    assert {record.id for record, _ in everywhere} == {active.id, retired.id, other.id}


async def test_delete_removes_record_from_all_queries(store: MemoryStore) -> None:
    record = make_record("deploy fails", lesson="check the schema")
    await store.add(record, [1.0, 0.0])
    await store.delete([record.id])
    assert await store.get(record.id) is None
    assert await store.vector_search(SCOPE, [1.0, 0.0], limit=5) == []
    assert await store.text_search(SCOPE, "schema", limit=5) == []


async def test_delete_removes_inbound_memory_links(store: MemoryStore) -> None:
    specific = make_record("BahnCard renewal")
    generic = make_record("subscription renewal")
    generic = generic.model_copy(
        update={
            "abstraction_level": 1,
            "links": [MemoryLink(type=MemoryLinkType.SUPPORTED_BY, memory_id=specific.id)],
        }
    )
    await store.add(specific, [1.0, 0.0])
    await store.add(generic, [0.0, 1.0])

    await store.delete([specific.id])

    remaining = await store.get(generic.id)
    assert remaining is not None
    assert remaining.links == []
