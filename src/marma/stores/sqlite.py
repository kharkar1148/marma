import asyncio
import re
import sqlite3
import threading
from collections.abc import Callable, Collection, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from marma.errors import ConfigurationError, MarmaError
from marma.models import Horizon, MemoryStatus, Scope, WisdomRecord
from marma.vectors import cosine_similarities

_TOKEN_PATTERN = re.compile(r"\w+")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT,
    app_id TEXT,
    namespace TEXT NOT NULL,
    trigger_condition TEXT NOT NULL,
    lesson TEXT NOT NULL,
    salience REAL NOT NULL,
    horizon TEXT NOT NULL,
    status TEXT NOT NULL,
    reinforcement_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_reinforced_at TEXT,
    expires_at TEXT,
    superseded_by TEXT,
    embedding BLOB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_scope
    ON memories (tenant_id, namespace, app_id, user_id, status);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    id UNINDEXED,
    text,
    tokenize = 'porter unicode61'
);
"""

_COLUMNS = (
    "id",
    "tenant_id",
    "user_id",
    "app_id",
    "namespace",
    "trigger_condition",
    "lesson",
    "salience",
    "horizon",
    "status",
    "reinforcement_count",
    "created_at",
    "updated_at",
    "last_reinforced_at",
    "expires_at",
    "superseded_by",
)


def _fmt(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _parse(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


def _scope_clause(scope: Scope | None, prefix: str = "") -> tuple[str, list[Any]]:
    if scope is None:
        return "1 = 1", []
    clause = (
        f"{prefix}tenant_id = ? AND {prefix}namespace = ? "
        f"AND {prefix}app_id IS ? AND {prefix}user_id IS ?"
    )
    return clause, [scope.tenant_id, scope.namespace, scope.app_id, scope.user_id]


def _record_params(record: WisdomRecord) -> list[Any]:
    return [
        record.id,
        record.scope.tenant_id,
        record.scope.user_id,
        record.scope.app_id,
        record.scope.namespace,
        record.trigger_condition,
        record.lesson,
        record.salience,
        record.horizon.value,
        record.status.value,
        record.reinforcement_count,
        _fmt(record.created_at),
        _fmt(record.updated_at),
        _fmt(record.last_reinforced_at),
        _fmt(record.expires_at),
        record.superseded_by,
    ]


def _row_to_record(row: sqlite3.Row) -> WisdomRecord:
    return WisdomRecord(
        id=row["id"],
        scope=Scope(
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            app_id=row["app_id"],
            namespace=row["namespace"],
        ),
        trigger_condition=row["trigger_condition"],
        lesson=row["lesson"],
        salience=row["salience"],
        horizon=Horizon(row["horizon"]),
        status=MemoryStatus(row["status"]),
        reinforcement_count=row["reinforcement_count"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        last_reinforced_at=_parse(row["last_reinforced_at"]),
        expires_at=_parse(row["expires_at"]),
        superseded_by=row["superseded_by"],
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
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._check_metadata(embedding_model, dimensions)

    def _check_metadata(self, embedding_model: str, dimensions: int) -> None:
        expected = {"embedding_model": embedding_model, "dimensions": str(dimensions)}
        with self._conn:
            for key, value in expected.items():
                row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
                if row is None:
                    self._conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (key, value))
                elif row["value"] != value:
                    raise ConfigurationError(
                        f"Database was built with {key}={row['value']!r}, but {value!r} is "
                        "configured. Use a new database path or restore the original setting."
                    )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    async def _run[T](self, operation: Callable[[sqlite3.Connection], T]) -> T:
        def job() -> T:
            with self._lock:
                return operation(self._conn)

        return await asyncio.to_thread(job)

    def _blob(self, embedding: Sequence[float]) -> bytes:
        if len(embedding) != self._dimensions:
            raise MarmaError(
                f"Expected an embedding of length {self._dimensions}, got {len(embedding)}"
            )
        return np.asarray(embedding, dtype=np.float32).tobytes()

    async def add(self, record: WisdomRecord, embedding: Sequence[float]) -> None:
        blob = self._blob(embedding)
        columns = ", ".join((*_COLUMNS, "embedding"))
        placeholders = ", ".join("?" * (len(_COLUMNS) + 1))

        def operation(conn: sqlite3.Connection) -> None:
            with conn:
                conn.execute(
                    f"INSERT INTO memories ({columns}) VALUES ({placeholders})",
                    [*_record_params(record), blob],
                )
                conn.execute(
                    "INSERT INTO memories_fts (id, text) VALUES (?, ?)",
                    (record.id, _fts_text(record)),
                )

        await self._run(operation)

    async def get(self, record_id: str) -> WisdomRecord | None:
        def operation(conn: sqlite3.Connection) -> WisdomRecord | None:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (record_id,)).fetchone()
            return _row_to_record(row) if row is not None else None

        return await self._run(operation)

    async def update(self, record: WisdomRecord, embedding: Sequence[float] | None = None) -> None:
        blob = self._blob(embedding) if embedding is not None else None
        assignments = ", ".join(f"{column} = ?" for column in _COLUMNS)

        def operation(conn: sqlite3.Connection) -> None:
            with conn:
                cursor = conn.execute(
                    f"UPDATE memories SET {assignments} WHERE id = ?",
                    [*_record_params(record), record.id],
                )
                if cursor.rowcount == 0:
                    raise KeyError(record.id)
                if blob is not None:
                    conn.execute(
                        "UPDATE memories SET embedding = ? WHERE id = ?", (blob, record.id)
                    )
                conn.execute("DELETE FROM memories_fts WHERE id = ?", (record.id,))
                conn.execute(
                    "INSERT INTO memories_fts (id, text) VALUES (?, ?)",
                    (record.id, _fts_text(record)),
                )

        await self._run(operation)

    async def delete(self, record_ids: Sequence[str]) -> None:
        if not record_ids:
            return
        placeholders = ", ".join("?" * len(record_ids))

        def operation(conn: sqlite3.Connection) -> None:
            with conn:
                conn.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", list(record_ids))
                conn.execute(
                    f"DELETE FROM memories_fts WHERE id IN ({placeholders})", list(record_ids)
                )

        await self._run(operation)

    async def scan(
        self, scope: Scope | None, statuses: Collection[MemoryStatus]
    ) -> list[tuple[WisdomRecord, list[float]]]:
        if not statuses:
            return []
        scope_sql, scope_params = _scope_clause(scope)
        status_values = [status.value for status in statuses]
        placeholders = ", ".join("?" * len(status_values))

        def operation(conn: sqlite3.Connection) -> list[tuple[WisdomRecord, list[float]]]:
            rows = conn.execute(
                f"SELECT * FROM memories WHERE {scope_sql} AND status IN ({placeholders})",
                [*scope_params, *status_values],
            ).fetchall()
            return [
                (_row_to_record(row), np.frombuffer(row["embedding"], dtype=np.float32).tolist())
                for row in rows
            ]

        return await self._run(operation)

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
        match_query = " OR ".join(f'"{token}"' for token in tokens)
        scope_sql, scope_params = _scope_clause(scope, prefix="m.")

        def operation(conn: sqlite3.Connection) -> list[tuple[WisdomRecord, float]]:
            rows = conn.execute(
                f"SELECT m.*, bm25(memories_fts) AS rank "
                f"FROM memories_fts JOIN memories m ON m.id = memories_fts.id "
                f"WHERE memories_fts MATCH ? AND {scope_sql} AND m.status = ? "
                f"ORDER BY rank LIMIT ?",
                [match_query, *scope_params, MemoryStatus.ACTIVE.value, limit],
            ).fetchall()
            return [(_row_to_record(row), float(-row["rank"])) for row in rows]

        return await self._run(operation)
