import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from marma.errors import ConfigurationError, MarmaError
from marma.models import Horizon, MemoryLink, MemoryLinkType, Scope, WisdomRecord
from marma.stores.sqlite import SQLiteStore

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = Scope(tenant_id="t1", user_id="u1", app_id=None)
MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "marma" / "stores" / "migrations"


def make_record(**overrides: object) -> WisdomRecord:
    values: dict[str, object] = {
        "scope": SCOPE,
        "trigger_condition": "deploy fails on staging",
        "lesson": "run migrations first",
        "salience": 0.7,
        "created_at": NOW,
        "updated_at": NOW,
    }
    values.update(overrides)
    return WisdomRecord.model_validate(values)


def open_store(path: Path, *, model: str = "m1", dimensions: int = 2) -> SQLiteStore:
    return SQLiteStore(path, embedding_model=model, dimensions=dimensions)


async def test_creates_missing_parent_directory(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "data" / "marma.db"
    store = open_store(path)
    try:
        assert path.exists()
    finally:
        await store.close()


async def test_data_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "marma.db"
    store = open_store(path)
    record = make_record(
        horizon=Horizon.SHORT_TERM,
        expires_at=NOW + timedelta(hours=1),
        reinforcement_count=3,
        last_reinforced_at=NOW,
    )
    await store.add(record, [0.6, 0.8])
    await store.close()

    reopened = open_store(path)
    assert await reopened.get(record.id) == record
    hits = await reopened.vector_search(SCOPE, [0.6, 0.8], limit=1)
    assert hits[0][0].id == record.id
    assert hits[0][1] > 0.99
    await reopened.close()


async def test_null_scope_fields_match_exactly(tmp_path: Path) -> None:
    store = open_store(tmp_path / "marma.db")
    with_user = make_record(scope=Scope(tenant_id="t1", user_id="u1"))
    without_user = make_record(scope=Scope(tenant_id="t1"))
    await store.add(with_user, [1.0, 0.0])
    await store.add(without_user, [1.0, 0.0])

    assert [r.id for r in await store.list_active(Scope(tenant_id="t1"))] == [without_user.id]
    assert [r.id for r in await store.list_active(Scope(tenant_id="t1", user_id="u1"))] == [
        with_user.id
    ]
    await store.close()


async def test_embedding_dimension_mismatch_is_rejected(tmp_path: Path) -> None:
    store = open_store(tmp_path / "marma.db", dimensions=2)
    with pytest.raises(MarmaError, match="length 2"):
        await store.add(make_record(), [1.0, 0.0, 0.0])
    await store.close()


def test_changing_embedding_model_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "marma.db"
    open_store(path, model="m1")
    with pytest.raises(ConfigurationError, match="embedding_model"):
        open_store(path, model="m2")


def test_changing_dimensions_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "marma.db"
    open_store(path, dimensions=2)
    with pytest.raises(ConfigurationError, match="dimensions"):
        open_store(path, dimensions=8)


async def test_update_missing_record_raises(tmp_path: Path) -> None:
    store = open_store(tmp_path / "marma.db")
    with pytest.raises(KeyError):
        await store.update(make_record())
    await store.close()


async def test_text_search_uses_stemming(tmp_path: Path) -> None:
    store = open_store(tmp_path / "marma.db")
    record = make_record(lesson="run the migrations first")
    await store.add(record, [1.0, 0.0])
    hits = await store.text_search(SCOPE, "migration", limit=5)
    assert [hit.id for hit, _ in hits] == [record.id]
    await store.close()


async def test_tags_round_trip_and_update(tmp_path: Path) -> None:
    store = open_store(tmp_path / "marma.db")
    record = make_record(tags=["travel", "budget"])
    await store.add(record, [1.0, 0.0])
    stored = await store.get(record.id)
    assert stored is not None
    assert stored.tags == ["travel", "budget"]

    await store.update(record.model_copy(update={"tags": ["health"]}))
    updated = await store.get(record.id)
    assert updated is not None
    assert updated.tags == ["health"]
    await store.close()


async def test_abstraction_level_and_links_round_trip(tmp_path: Path) -> None:
    store = open_store(tmp_path / "marma.db")
    record = make_record(
        abstraction_level=1,
        links=[MemoryLink(type=MemoryLinkType.SUPPORTED_BY, memory_id="specific-id")],
    )

    await store.add(record, [1.0, 0.0])
    stored = await store.get(record.id)

    assert stored == record
    await store.close()


async def test_database_migrations_run_on_open(tmp_path: Path) -> None:
    path = tmp_path / "marma.db"
    store = open_store(path)
    await store.close()

    connection = sqlite3.connect(path)
    try:
        revision = connection.execute("SELECT version_num FROM alembic_version").fetchone()
        columns = {row[1] for row in connection.execute("PRAGMA table_info(memories)")}
        assert revision == ("0007_remove_document_version_metadata",)
        document_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(documents)")
        }
        assert {"status", "error", "processing_stats"} <= document_columns
        assert not {"version", "content_hash"} & document_columns
        evidence_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(memory_evidence)")
        }
        assert "document_version" not in evidence_columns
        assert {"tags", "abstraction_level", "links", "rule_key", "retirement_reason"} <= columns
        assert "superseded_by" not in columns
        assert (
            connection.execute(
                "SELECT name FROM sqlite_master WHERE name = 'memories_fts'"
            ).fetchone()
            is not None
        )
    finally:
        connection.close()

    reopened = open_store(path)
    await reopened.close()


async def test_migration_moves_superseded_by_into_links(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    legacy_engine = create_engine(f"sqlite:///{path}")
    with legacy_engine.connect() as connection:
        config = Config()
        config.set_main_option("script_location", str(MIGRATIONS_DIR))
        config.attributes["connection"] = connection
        command.upgrade(config, "0001_initial")
        connection.execute(text("DELETE FROM alembic_version"))
        connection.execute(
            text(
                "INSERT INTO memories (id, tenant_id, user_id, app_id, namespace, "
                "trigger_condition, lesson, tags, salience, horizon, status, "
                "reinforcement_count, created_at, updated_at, last_reinforced_at, "
                "expires_at, superseded_by, embedding) VALUES "
                "('old-id', 't1', 'u1', NULL, 'default', 'trigger', 'lesson', '[]', "
                "0.7, 'long_term', 'superseded', 0, '2026-01-01T00:00:00+00:00', "
                "'2026-01-01T00:00:00+00:00', NULL, NULL, 'new-id', :embedding)"
            ),
            {"embedding": bytes(8)},
        )
        connection.commit()
    legacy_engine.dispose()

    store = open_store(path)
    old = await store.get("old-id")
    assert old is not None
    assert old.abstraction_level == 0
    assert old.links == [MemoryLink(type=MemoryLinkType.SUPERSEDED_BY, memory_id="new-id")]
    await store.close()


async def test_migration_from_0002_adds_document_tables(tmp_path: Path) -> None:
    path = tmp_path / "v2.db"
    legacy_engine = create_engine(f"sqlite:///{path}")
    with legacy_engine.connect() as legacy_connection:
        config = Config()
        config.set_main_option("script_location", str(MIGRATIONS_DIR))
        config.attributes["connection"] = legacy_connection
        command.upgrade(config, "0002_generalized_memories")
        legacy_connection.execute(
            text(
                "INSERT INTO memories (id, tenant_id, user_id, app_id, namespace, "
                "trigger_condition, lesson, tags, salience, horizon, status, "
                "reinforcement_count, created_at, updated_at, last_reinforced_at, "
                "expires_at, embedding) VALUES "
                "('legacy-id', 't1', 'u1', NULL, 'default', 'trigger', 'lesson', '[]', "
                "0.7, 'long_term', 'active', 0, '2026-01-01T00:00:00+00:00', "
                "'2026-01-01T00:00:00+00:00', NULL, NULL, :embedding)"
            ),
            {"embedding": bytes(8)},
        )
        legacy_connection.commit()
    legacy_engine.dispose()

    store = open_store(path)
    try:
        legacy = await store.get("legacy-id")
        assert legacy is not None
        assert legacy.rule_key is None
        assert legacy.retirement_reason is None
        assert legacy.status.value == "active"
    finally:
        await store.close()

    connection = sqlite3.connect(path)
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert {"documents", "document_chunks", "memory_evidence"} <= tables
        columns = {row[1] for row in connection.execute("PRAGMA table_info(memories)")}
        assert {"rule_key", "retirement_reason"} <= columns
        revision = connection.execute("SELECT version_num FROM alembic_version").fetchone()
        assert revision == ("0007_remove_document_version_metadata",)
    finally:
        connection.close()


async def test_text_search_treats_input_as_data(tmp_path: Path) -> None:
    store = open_store(tmp_path / "marma.db")
    record = make_record(trigger_condition="x", lesson="safe lesson")
    await store.add(record, [1.0, 0.0])
    hostile = "'; DROP TABLE memories; --"
    assert await store.text_search(SCOPE, hostile, limit=5) == []
    assert await store.get(record.id) == record
    await store.close()
