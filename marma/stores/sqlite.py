import json
import re
from collections.abc import Collection, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import (
    Column,
    Float,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    and_,
    bindparam,
    delete,
    insert,
    select,
    update,
)
from sqlalchemy import create_engine as create_sync_engine
from sqlalchemy import text as sql_text
from sqlalchemy.engine import Row
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.sql.elements import ColumnElement

from marma.errors import ConfigurationError, MarmaError
from marma.models import Horizon, MemoryStatus, Scope, WisdomRecord
from marma.vectors import cosine_similarities

_TOKEN_PATTERN = re.compile(r"\w+")

metadata = MetaData()

meta = Table(
    "meta",
    metadata,
    Column("key", String, primary_key=True),
    Column("value", String, nullable=False),
)

memories = Table(
    "memories",
    metadata,
    Column("id", String, primary_key=True),
    Column("tenant_id", String, nullable=False),
    Column("user_id", String),
    Column("app_id", String),
    Column("namespace", String, nullable=False),
    Column("trigger_condition", String, nullable=False),
    Column("lesson", String, nullable=False),
    Column("tags", Text, nullable=False, server_default="[]"),
    Column("salience", Float, nullable=False),
    Column("horizon", String, nullable=False),
    Column("status", String, nullable=False),
    Column("reinforcement_count", Integer, nullable=False),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("last_reinforced_at", String),
    Column("expires_at", String),
    Column("superseded_by", String),
    Column("embedding", LargeBinary, nullable=False),
)

Index(
    "idx_memories_scope",
    memories.c.tenant_id,
    memories.c.namespace,
    memories.c.app_id,
    memories.c.user_id,
    memories.c.status,
)

# FTS5 has no SQLAlchemy construct, so the virtual table is created with raw DDL.
_FTS_DDL = """
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    id UNINDEXED,
    text,
    tokenize = 'porter unicode61'
)
"""


def _fmt(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _parse(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


def _same_or_null(column: ColumnElement[str], value: str | None) -> ColumnElement[bool]:
    return column.is_(None) if value is None else column == value


def _scope_condition(scope: Scope) -> ColumnElement[bool]:
    return and_(
        memories.c.tenant_id == scope.tenant_id,
        memories.c.namespace == scope.namespace,
        _same_or_null(memories.c.app_id, scope.app_id),
        _same_or_null(memories.c.user_id, scope.user_id),
    )


def _record_values(record: WisdomRecord) -> dict[str, Any]:
    return {
        "tenant_id": record.scope.tenant_id,
        "user_id": record.scope.user_id,
        "app_id": record.scope.app_id,
        "namespace": record.scope.namespace,
        "trigger_condition": record.trigger_condition,
        "lesson": record.lesson,
        "tags": json.dumps(record.tags),
        "salience": record.salience,
        "horizon": record.horizon.value,
        "status": record.status.value,
        "reinforcement_count": record.reinforcement_count,
        "created_at": _fmt(record.created_at),
        "updated_at": _fmt(record.updated_at),
        "last_reinforced_at": _fmt(record.last_reinforced_at),
        "expires_at": _fmt(record.expires_at),
        "superseded_by": record.superseded_by,
    }


def _row_to_record(row: Row[Any]) -> WisdomRecord:
    values = row._mapping
    return WisdomRecord(
        id=values["id"],
        scope=Scope(
            tenant_id=values["tenant_id"],
            user_id=values["user_id"],
            app_id=values["app_id"],
            namespace=values["namespace"],
        ),
        trigger_condition=values["trigger_condition"],
        lesson=values["lesson"],
        tags=json.loads(values["tags"]) if values["tags"] else [],
        salience=values["salience"],
        horizon=Horizon(values["horizon"]),
        status=MemoryStatus(values["status"]),
        reinforcement_count=values["reinforcement_count"],
        created_at=datetime.fromisoformat(values["created_at"]),
        updated_at=datetime.fromisoformat(values["updated_at"]),
        last_reinforced_at=_parse(values["last_reinforced_at"]),
        expires_at=_parse(values["expires_at"]),
        superseded_by=values["superseded_by"],
    )


def _fts_text(record: WisdomRecord) -> str:
    return f"{record.trigger_condition} {record.lesson}"


class SQLiteStore:
    def __init__(
        self,
        path: str | Path,
        *,
        embedding_model: str,
        dimensions: int,
    ) -> None:
        self._dimensions = dimensions
        sync_engine = create_sync_engine(f"sqlite:///{path}")
        try:
            self._prepare(sync_engine, embedding_model, dimensions)
        finally:
            sync_engine.dispose()
        self._engine: AsyncEngine = create_async_engine(f"sqlite+aiosqlite:///{path}")

    @staticmethod
    def _prepare(engine: Any, embedding_model: str, dimensions: int) -> None:
        expected = {"embedding_model": embedding_model, "dimensions": str(dimensions)}
        with engine.connect() as conn:
            conn.exec_driver_sql("PRAGMA journal_mode=WAL")
            metadata.create_all(conn)
            columns = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(memories)")}
            if "tags" not in columns:
                conn.exec_driver_sql(
                    "ALTER TABLE memories ADD COLUMN tags TEXT NOT NULL DEFAULT '[]'"
                )
            conn.exec_driver_sql(_FTS_DDL)
            for key, value in expected.items():
                stored = conn.execute(
                    select(meta.c.value).where(meta.c.key == key)
                ).scalar_one_or_none()
                if stored is None:
                    conn.execute(insert(meta).values(key=key, value=value))
                elif stored != value:
                    raise ConfigurationError(
                        f"Database was built with {key}={stored!r}, but {value!r} is "
                        "configured. Use a new database path or restore the original setting."
                    )
            conn.commit()

    async def close(self) -> None:
        await self._engine.dispose()

    def _blob(self, embedding: Sequence[float]) -> bytes:
        if len(embedding) != self._dimensions:
            raise MarmaError(
                f"Expected an embedding of length {self._dimensions}, got {len(embedding)}"
            )
        return np.asarray(embedding, dtype=np.float32).tobytes()

    async def add(self, record: WisdomRecord, embedding: Sequence[float]) -> None:
        blob = self._blob(embedding)
        async with self._engine.begin() as conn:
            await conn.execute(
                insert(memories).values(id=record.id, embedding=blob, **_record_values(record))
            )
            await conn.execute(
                sql_text("INSERT INTO memories_fts (id, text) VALUES (:id, :text)"),
                {"id": record.id, "text": _fts_text(record)},
            )

    async def get(self, record_id: str) -> WisdomRecord | None:
        async with self._engine.connect() as conn:
            row = (await conn.execute(select(memories).where(memories.c.id == record_id))).first()
        return _row_to_record(row) if row is not None else None

    async def update(self, record: WisdomRecord, embedding: Sequence[float] | None = None) -> None:
        values: dict[str, Any] = _record_values(record)
        if embedding is not None:
            values["embedding"] = self._blob(embedding)
        async with self._engine.begin() as conn:
            result = await conn.execute(
                update(memories).where(memories.c.id == record.id).values(**values)
            )
            if result.rowcount == 0:
                raise KeyError(record.id)
            await conn.execute(
                sql_text("DELETE FROM memories_fts WHERE id = :id"), {"id": record.id}
            )
            await conn.execute(
                sql_text("INSERT INTO memories_fts (id, text) VALUES (:id, :text)"),
                {"id": record.id, "text": _fts_text(record)},
            )

    async def delete(self, record_ids: Sequence[str]) -> None:
        if not record_ids:
            return
        ids = list(record_ids)
        async with self._engine.begin() as conn:
            await conn.execute(delete(memories).where(memories.c.id.in_(ids)))
            await conn.execute(
                sql_text("DELETE FROM memories_fts WHERE id IN :ids").bindparams(
                    bindparam("ids", expanding=True)
                ),
                {"ids": ids},
            )

    async def scan(
        self, scope: Scope | None, statuses: Collection[MemoryStatus]
    ) -> list[tuple[WisdomRecord, list[float]]]:
        if not statuses:
            return []
        conditions: list[ColumnElement[bool]] = [
            memories.c.status.in_([status.value for status in statuses])
        ]
        if scope is not None:
            conditions.append(_scope_condition(scope))
        async with self._engine.connect() as conn:
            rows = (await conn.execute(select(memories).where(and_(*conditions)))).all()
        return [
            (
                _row_to_record(row),
                np.frombuffer(row._mapping["embedding"], dtype=np.float32).tolist(),
            )
            for row in rows
        ]

    async def list_active(self, scope: Scope) -> list[WisdomRecord]:
        return [record for record, _ in await self.scan(scope, [MemoryStatus.ACTIVE])]

    async def vector_search(
        self, scope: Scope, embedding: Sequence[float], limit: int
    ) -> list[tuple[WisdomRecord, float]]:
        candidates = await self.scan(scope, [MemoryStatus.ACTIVE])
        if not candidates:
            return []
        matrix = np.asarray([vector for _, vector in candidates], dtype=np.float32)
        similarities = cosine_similarities(matrix, np.asarray(embedding, dtype=np.float32))
        order = np.argsort(-similarities)[:limit]
        return [(candidates[int(i)][0], float(similarities[i])) for i in order]

    async def text_search(
        self, scope: Scope, query: str, limit: int
    ) -> list[tuple[WisdomRecord, float]]:
        tokens = sorted(set(_TOKEN_PATTERN.findall(query.lower())))
        if not tokens:
            return []
        # FTS5 MATCH and bm25() have no SQLAlchemy equivalent, so this one query stays raw.
        # Every value is a bound parameter; the match string is built from \w+ tokens only.
        statement = sql_text(
            "SELECT m.*, bm25(memories_fts) AS rank "
            "FROM memories_fts JOIN memories m ON m.id = memories_fts.id "
            "WHERE memories_fts MATCH :match AND m.tenant_id = :tenant_id "
            "AND m.namespace = :namespace AND m.app_id IS :app_id "
            "AND m.user_id IS :user_id AND m.status = :status "
            "ORDER BY rank LIMIT :limit"
        )
        params = {
            "match": " OR ".join(f'"{token}"' for token in tokens),
            "tenant_id": scope.tenant_id,
            "namespace": scope.namespace,
            "app_id": scope.app_id,
            "user_id": scope.user_id,
            "status": MemoryStatus.ACTIVE.value,
            "limit": limit,
        }
        async with self._engine.connect() as conn:
            rows = (await conn.execute(statement, params)).all()
        return [(_row_to_record(row), float(-row._mapping["rank"])) for row in rows]
