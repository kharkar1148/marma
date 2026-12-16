import json
import re
from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from sqlalchemy import bindparam, delete, select, text
from sqlalchemy import create_engine as create_sync_engine
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session

from marma.errors import ConfigurationError, MarmaError
from marma.models import (
    DocumentChunk,
    DocumentKind,
    DocumentProcessingStats,
    DocumentStatus,
    DocumentVersion,
    Horizon,
    MemoryEvidence,
    MemoryLink,
    MemoryStatus,
    Scope,
    WisdomRecord,
)
from marma.stores.migrations.runner import upgrade_schema
from marma.stores.orm import (
    DocumentChunkRow,
    DocumentRow,
    MemoryEvidenceRow,
    MemoryRow,
    MetaRow,
)
from marma.vectors import cosine_similarities

_TOKEN_PATTERN = re.compile(r"\w+")


def _fmt(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _parse(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


def _scope_filters(scope: Scope) -> tuple[Any, ...]:
    return (
        MemoryRow.tenant_id == scope.tenant_id,
        MemoryRow.namespace == scope.namespace,
        MemoryRow.app_id.is_(None) if scope.app_id is None else MemoryRow.app_id == scope.app_id,
        MemoryRow.user_id.is_(None)
        if scope.user_id is None
        else MemoryRow.user_id == scope.user_id,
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
        "abstraction_level": record.abstraction_level,
        "links": json.dumps([link.model_dump(mode="json") for link in record.links]),
        "rule_key": record.rule_key,
        "retirement_reason": record.retirement_reason,
    }


def _document_scope_filters(scope: Scope) -> tuple[Any, ...]:
    return (
        DocumentRow.tenant_id == scope.tenant_id,
        DocumentRow.namespace == scope.namespace,
        DocumentRow.app_id.is_(None)
        if scope.app_id is None
        else DocumentRow.app_id == scope.app_id,
        DocumentRow.user_id.is_(None)
        if scope.user_id is None
        else DocumentRow.user_id == scope.user_id,
    )


def _row_to_document(row: DocumentRow) -> DocumentVersion:
    return DocumentVersion(
        id=row.id,
        scope=Scope(
            tenant_id=row.tenant_id,
            user_id=row.user_id,
            app_id=row.app_id,
            namespace=row.namespace,
        ),
        document_key=row.document_key,
        title=row.title,
        kind=DocumentKind(row.kind),
        version=row.version,
        content_hash=row.content_hash,
        source_uri=row.source_uri,
        effective_at=_parse(row.effective_at),
        ingested_at=datetime.fromisoformat(row.ingested_at),
        status=cast(DocumentStatus, row.status),
        error=row.error,
        stats=(
            DocumentProcessingStats.model_validate_json(row.processing_stats)
            if row.processing_stats
            else None
        ),
    )


def _row_to_chunk(row: DocumentChunkRow) -> DocumentChunk:
    return DocumentChunk(
        id=row.id,
        document_id=row.document_id,
        ordinal=row.ordinal,
        text=row.text,
        section=row.section,
        page=row.page,
    )


def _row_to_evidence(row: MemoryEvidenceRow) -> MemoryEvidence:
    return MemoryEvidence(
        id=row.id,
        memory_id=row.memory_id,
        origin_kind=cast(
            Literal["manual", "event", "experience", "document", "legacy"], row.origin_kind
        ),
        source_id=row.source_id,
        document_id=row.document_id,
        chunk_id=row.chunk_id,
        quote=row.quote,
        section=row.section,
        page=row.page,
        document_title=row.document_title,
        document_version=row.document_version,
        active=row.active,
        created_at=datetime.fromisoformat(row.created_at),
        withdrawn_at=_parse(row.withdrawn_at),
    )


def _row_to_record(row: MemoryRow) -> WisdomRecord:
    return WisdomRecord(
        id=row.id,
        scope=Scope(
            tenant_id=row.tenant_id,
            user_id=row.user_id,
            app_id=row.app_id,
            namespace=row.namespace,
        ),
        trigger_condition=row.trigger_condition,
        lesson=row.lesson,
        tags=json.loads(row.tags) if row.tags else [],
        salience=row.salience,
        horizon=Horizon(row.horizon),
        status=MemoryStatus(row.status),
        reinforcement_count=row.reinforcement_count,
        created_at=datetime.fromisoformat(row.created_at),
        updated_at=datetime.fromisoformat(row.updated_at),
        last_reinforced_at=_parse(row.last_reinforced_at),
        expires_at=_parse(row.expires_at),
        abstraction_level=cast(Literal[0, 1], row.abstraction_level),
        links=[MemoryLink.model_validate(link) for link in json.loads(row.links or "[]")],
        rule_key=row.rule_key,
        retirement_reason=row.retirement_reason,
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
        db_path = Path(path).expanduser()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        sync_engine = create_sync_engine(f"sqlite:///{db_path}")
        try:
            self._prepare(sync_engine, embedding_model, dimensions)
        finally:
            sync_engine.dispose()
        self._engine: AsyncEngine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
        self._sessions = async_sessionmaker(self._engine, expire_on_commit=False)

    @staticmethod
    def _prepare(engine: Any, embedding_model: str, dimensions: int) -> None:
        expected = {"embedding_model": embedding_model, "dimensions": str(dimensions)}
        with engine.connect() as connection:
            connection.exec_driver_sql("PRAGMA journal_mode=WAL")
            upgrade_schema(connection)
            connection.commit()

        with Session(engine) as session, session.begin():
            for key, value in expected.items():
                row = session.get(MetaRow, key)
                if row is None:
                    session.add(MetaRow(key=key, value=value))
                elif row.value != value:
                    raise ConfigurationError(
                        f"Database was built with {key}={row.value!r}, but {value!r} is "
                        "configured. Use a new database path or restore the original setting."
                    )

    async def close(self) -> None:
        await self._engine.dispose()

    def _blob(self, embedding: Sequence[float]) -> bytes:
        if len(embedding) != self._dimensions:
            raise MarmaError(
                f"Expected an embedding of length {self._dimensions}, got {len(embedding)}"
            )
        return np.asarray(embedding, dtype=np.float32).tobytes()

    async def add(self, record: WisdomRecord, embedding: Sequence[float]) -> None:
        row = MemoryRow(
            id=record.id,
            embedding=self._blob(embedding),
            **_record_values(record),
        )
        async with self._sessions.begin() as session:
            session.add(row)
            await session.flush()
            await session.execute(
                text("INSERT INTO memories_fts (id, text) VALUES (:id, :text)"),
                {"id": record.id, "text": _fts_text(record)},
            )

    async def get(self, record_id: str) -> WisdomRecord | None:
        async with self._sessions() as session:
            row = await session.get(MemoryRow, record_id)
            return _row_to_record(row) if row is not None else None

    async def update(self, record: WisdomRecord, embedding: Sequence[float] | None = None) -> None:
        async with self._sessions.begin() as session:
            row = await session.get(MemoryRow, record.id)
            if row is None:
                raise KeyError(record.id)
            for key, value in _record_values(record).items():
                setattr(row, key, value)
            if embedding is not None:
                row.embedding = self._blob(embedding)
            await session.flush()
            await session.execute(
                text("DELETE FROM memories_fts WHERE id = :id"), {"id": record.id}
            )
            await session.execute(
                text("INSERT INTO memories_fts (id, text) VALUES (:id, :text)"),
                {"id": record.id, "text": _fts_text(record)},
            )

    async def delete(self, record_ids: Sequence[str]) -> None:
        if not record_ids:
            return
        ids = list(record_ids)
        deleted_ids = set(ids)
        async with self._sessions.begin() as session:
            rows = (await session.scalars(select(MemoryRow))).all()
            for row in rows:
                if row.id in deleted_ids:
                    continue
                links = json.loads(row.links or "[]")
                filtered = [link for link in links if link.get("memory_id") not in deleted_ids]
                if filtered != links:
                    row.links = json.dumps(filtered)
            await session.execute(delete(MemoryRow).where(MemoryRow.id.in_(ids)))
            await session.execute(
                delete(MemoryEvidenceRow).where(MemoryEvidenceRow.memory_id.in_(ids))
            )
            await session.execute(
                text("DELETE FROM memories_fts WHERE id IN :ids").bindparams(
                    bindparam("ids", expanding=True)
                ),
                {"ids": ids},
            )

    async def scan(
        self, scope: Scope | None, statuses: Collection[MemoryStatus]
    ) -> list[tuple[WisdomRecord, list[float]]]:
        if not statuses:
            return []
        statement = select(MemoryRow).where(
            MemoryRow.status.in_([status.value for status in statuses])
        )
        if scope is not None:
            statement = statement.where(*_scope_filters(scope))
        async with self._sessions() as session:
            rows = (await session.scalars(statement)).all()
        return [
            (
                _row_to_record(row),
                np.frombuffer(row.embedding, dtype=np.float32).tolist(),
            )
            for row in rows
        ]

    async def list_active(self, scope: Scope) -> list[WisdomRecord]:
        return [record for record, _ in await self.scan(scope, [MemoryStatus.ACTIVE])]

    async def vector_search(
        self,
        scope: Scope,
        embedding: Sequence[float],
        limit: int,
        *,
        abstraction_level: int | None = None,
    ) -> list[tuple[WisdomRecord, float]]:
        candidates = await self.scan(scope, [MemoryStatus.ACTIVE])
        if abstraction_level is not None:
            candidates = [
                (record, vector)
                for record, vector in candidates
                if record.abstraction_level == abstraction_level
            ]
        if not candidates:
            return []
        matrix = np.asarray([vector for _, vector in candidates], dtype=np.float32)
        similarities = cosine_similarities(matrix, np.asarray(embedding, dtype=np.float32))
        order = np.argsort(-similarities)[:limit]
        return [(candidates[int(i)][0], float(similarities[i])) for i in order]

    async def text_search(
        self,
        scope: Scope,
        query: str,
        limit: int,
        *,
        abstraction_level: int | None = None,
    ) -> list[tuple[WisdomRecord, float]]:
        tokens = sorted(set(_TOKEN_PATTERN.findall(query.lower())))
        if not tokens:
            return []
        statement = text(
            "SELECT m.id, bm25(memories_fts) AS rank "
            "FROM memories_fts JOIN memories m ON m.id = memories_fts.id "
            "WHERE memories_fts MATCH :match AND m.tenant_id = :tenant_id "
            "AND m.namespace = :namespace AND m.app_id IS :app_id "
            "AND m.user_id IS :user_id AND m.status = :status "
            "AND (:abstraction_level IS NULL OR m.abstraction_level = :abstraction_level) "
            "ORDER BY rank LIMIT :limit"
        )
        params = {
            "match": " OR ".join(f'"{token}"' for token in tokens),
            "tenant_id": scope.tenant_id,
            "namespace": scope.namespace,
            "app_id": scope.app_id,
            "user_id": scope.user_id,
            "status": MemoryStatus.ACTIVE.value,
            "abstraction_level": abstraction_level,
            "limit": limit,
        }
        async with self._sessions() as session:
            ranked_ids = (await session.execute(statement, params)).all()
            if not ranked_ids:
                return []
            ids = [row.id for row in ranked_ids]
            rows = (await session.scalars(select(MemoryRow).where(MemoryRow.id.in_(ids)))).all()
        by_id = {row.id: row for row in rows}
        return [
            (_row_to_record(by_id[row.id]), float(-row.rank))
            for row in ranked_ids
            if row.id in by_id
        ]

    async def add_document(
        self, document: DocumentVersion, chunks: Sequence[DocumentChunk]
    ) -> None:
        scope = document.scope
        async with self._sessions.begin() as session:
            session.add(
                DocumentRow(
                    id=document.id,
                    tenant_id=scope.tenant_id,
                    user_id=scope.user_id,
                    app_id=scope.app_id,
                    namespace=scope.namespace,
                    document_key=document.document_key,
                    title=document.title,
                    kind=document.kind.value,
                    version=document.version,
                    content_hash=document.content_hash,
                    source_uri=document.source_uri,
                    effective_at=_fmt(document.effective_at),
                    ingested_at=_fmt(document.ingested_at) or "",
                    status=document.status,
                    error=document.error,
                    processing_stats=(
                        document.stats.model_dump_json() if document.stats is not None else None
                    ),
                )
            )
            await session.flush()
            for chunk in chunks:
                session.add(
                    DocumentChunkRow(
                        id=chunk.id,
                        document_id=document.id,
                        ordinal=chunk.ordinal,
                        section=chunk.section,
                        page=chunk.page,
                        text=chunk.text,
                    )
                )

    async def get_document(self, document_id: str) -> DocumentVersion | None:
        async with self._sessions() as session:
            row = await session.get(DocumentRow, document_id)
            return _row_to_document(row) if row is not None else None

    async def latest_document(self, scope: Scope, document_key: str) -> DocumentVersion | None:
        statement = (
            select(DocumentRow)
            .where(DocumentRow.document_key == document_key, *_document_scope_filters(scope))
            .order_by(DocumentRow.version.desc())
            .limit(1)
        )
        async with self._sessions() as session:
            row = await session.scalar(statement)
            return _row_to_document(row) if row is not None else None

    async def find_document_by_hash(
        self, scope: Scope, document_key: str, content_hash: str
    ) -> DocumentVersion | None:
        statement = (
            select(DocumentRow)
            .where(
                DocumentRow.document_key == document_key,
                DocumentRow.content_hash == content_hash,
                *_document_scope_filters(scope),
            )
            .order_by(DocumentRow.version.desc())
            .limit(1)
        )
        async with self._sessions() as session:
            row = await session.scalar(statement)
            return _row_to_document(row) if row is not None else None

    async def list_documents(self, scope: Scope) -> list[DocumentVersion]:
        statement = (
            select(DocumentRow)
            .where(*_document_scope_filters(scope))
            .order_by(DocumentRow.document_key, DocumentRow.version)
        )
        async with self._sessions() as session:
            rows = (await session.scalars(statement)).all()
            return [_row_to_document(row) for row in rows]

    async def update_document_status(
        self,
        document_id: str,
        status: DocumentStatus,
        *,
        error: str | None = None,
        stats: DocumentProcessingStats | None = None,
    ) -> None:
        async with self._sessions.begin() as session:
            row = await session.get(DocumentRow, document_id)
            if row is None:
                return
            row.status = status
            row.error = error
            row.processing_stats = stats.model_dump_json() if stats is not None else None

    async def unfinished_documents(self) -> list[DocumentVersion]:
        statement = (
            select(DocumentRow)
            .where(DocumentRow.status.in_(("pending", "processing")))
            .order_by(DocumentRow.ingested_at, DocumentRow.id)
        )
        async with self._sessions() as session:
            rows = (await session.scalars(statement)).all()
            return [_row_to_document(row) for row in rows]

    async def list_chunks(self, document_id: str) -> list[DocumentChunk]:
        statement = (
            select(DocumentChunkRow)
            .where(DocumentChunkRow.document_id == document_id)
            .order_by(DocumentChunkRow.ordinal)
        )
        async with self._sessions() as session:
            rows = (await session.scalars(statement)).all()
            return [_row_to_chunk(row) for row in rows]

    async def get_chunk(self, chunk_id: str) -> DocumentChunk | None:
        async with self._sessions() as session:
            row = await session.get(DocumentChunkRow, chunk_id)
            return _row_to_chunk(row) if row is not None else None

    async def memories_from_document(self, document_id: str) -> list[WisdomRecord]:
        evidence_statement = select(MemoryEvidenceRow.memory_id).where(
            MemoryEvidenceRow.document_id == document_id,
            MemoryEvidenceRow.origin_kind == "document",
            MemoryEvidenceRow.active.is_(True),
        )
        async with self._sessions() as session:
            memory_ids = sorted(set((await session.scalars(evidence_statement)).all()))
            if not memory_ids:
                return []
            rows = (
                await session.scalars(select(MemoryRow).where(MemoryRow.id.in_(memory_ids)))
            ).all()
            return [_row_to_record(row) for row in rows]

    async def attach_evidence(self, evidence: MemoryEvidence) -> None:
        statement = select(MemoryEvidenceRow).where(
            MemoryEvidenceRow.memory_id == evidence.memory_id,
            MemoryEvidenceRow.origin_kind == evidence.origin_kind,
            MemoryEvidenceRow.source_id == evidence.source_id,
            MemoryEvidenceRow.chunk_id.is_(None)
            if evidence.chunk_id is None
            else MemoryEvidenceRow.chunk_id == evidence.chunk_id,
        )
        async with self._sessions.begin() as session:
            existing = await session.scalar(statement)
            if existing is not None:
                if not existing.active:
                    existing.active = True
                    existing.withdrawn_at = None
                return
            session.add(
                MemoryEvidenceRow(
                    id=evidence.id,
                    memory_id=evidence.memory_id,
                    origin_kind=evidence.origin_kind,
                    source_id=evidence.source_id,
                    document_id=evidence.document_id,
                    chunk_id=evidence.chunk_id,
                    quote=evidence.quote,
                    section=evidence.section,
                    page=evidence.page,
                    document_title=evidence.document_title,
                    document_version=evidence.document_version,
                    active=evidence.active,
                    created_at=_fmt(evidence.created_at) or "",
                    withdrawn_at=_fmt(evidence.withdrawn_at),
                )
            )

    async def list_evidence(
        self, memory_ids: Sequence[str], *, active_only: bool = True
    ) -> list[MemoryEvidence]:
        if not memory_ids:
            return []
        statement = select(MemoryEvidenceRow).where(
            MemoryEvidenceRow.memory_id.in_(list(memory_ids))
        )
        if active_only:
            statement = statement.where(MemoryEvidenceRow.active.is_(True))
        statement = statement.order_by(MemoryEvidenceRow.created_at, MemoryEvidenceRow.id)
        async with self._sessions() as session:
            rows = (await session.scalars(statement)).all()
            return [_row_to_evidence(row) for row in rows]

    async def withdraw_document_evidence(self, document_id: str) -> list[str]:
        now = datetime.now(UTC).isoformat()
        statement = select(MemoryEvidenceRow).where(
            MemoryEvidenceRow.document_id == document_id,
            MemoryEvidenceRow.active.is_(True),
        )
        async with self._sessions.begin() as session:
            rows = (await session.scalars(statement)).all()
            affected = sorted({row.memory_id for row in rows})
            for row in rows:
                row.active = False
                row.withdrawn_at = now
            return affected

    async def delete_document_evidence(self, document_id: str) -> tuple[list[str], int]:
        statement = select(MemoryEvidenceRow).where(MemoryEvidenceRow.document_id == document_id)
        async with self._sessions.begin() as session:
            rows = (await session.scalars(statement)).all()
            affected = sorted({row.memory_id for row in rows})
            await session.execute(
                delete(MemoryEvidenceRow).where(MemoryEvidenceRow.document_id == document_id)
            )
            return affected, len(rows)

    async def delete_document(self, document_id: str) -> None:
        async with self._sessions.begin() as session:
            await session.execute(
                delete(DocumentChunkRow).where(DocumentChunkRow.document_id == document_id)
            )
            await session.execute(delete(DocumentRow).where(DocumentRow.id == document_id))
