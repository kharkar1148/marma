import re
from collections.abc import AsyncIterator, Collection, Sequence
from contextlib import asynccontextmanager

import numpy as np

from marma.models import (
    DocumentChunk,
    DocumentProcessingStats,
    DocumentSource,
    DocumentStatus,
    MemoryEvidence,
    MemoryStatus,
    Scope,
    WisdomRecord,
)
from marma.vectors import cosine_similarities

_TOKEN_PATTERN = re.compile(r"\w+")


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_PATTERN.findall(text.lower()))


class InMemoryStore:
    def __init__(self) -> None:
        self._records: dict[str, WisdomRecord] = {}
        self._embeddings: dict[str, np.ndarray] = {}
        self._documents: dict[str, DocumentSource] = {}
        self._chunks: dict[str, DocumentChunk] = {}
        self._evidence: dict[str, MemoryEvidence] = {}

    async def close(self) -> None:
        return None

    @asynccontextmanager
    async def document_transaction(self) -> AsyncIterator[None]:
        # The in-memory operations in this transaction do not suspend.
        records = self._records.copy()
        embeddings = self._embeddings.copy()
        documents = self._documents.copy()
        chunks = self._chunks.copy()
        evidence = self._evidence.copy()
        try:
            yield
        except BaseException:
            self._records = records
            self._embeddings = embeddings
            self._documents = documents
            self._chunks = chunks
            self._evidence = evidence
            raise

    async def add(self, record: WisdomRecord, embedding: Sequence[float]) -> None:
        self._records[record.id] = record
        self._embeddings[record.id] = np.asarray(embedding, dtype=np.float32)

    async def get(self, record_id: str) -> WisdomRecord | None:
        return self._records.get(record_id)

    async def update(self, record: WisdomRecord, embedding: Sequence[float] | None = None) -> None:
        if record.id not in self._records:
            raise KeyError(record.id)
        self._records[record.id] = record
        if embedding is not None:
            self._embeddings[record.id] = np.asarray(embedding, dtype=np.float32)

    async def delete(self, record_ids: Sequence[str]) -> None:
        deleted = set(record_ids)
        if not deleted:
            return
        for record_id, record in list(self._records.items()):
            if record_id in deleted:
                continue
            links = [link for link in record.links if link.memory_id not in deleted]
            if links != record.links:
                self._records[record_id] = record.model_copy(update={"links": links})
        for record_id in record_ids:
            self._records.pop(record_id, None)
            self._embeddings.pop(record_id, None)
        for evidence_id, evidence in list(self._evidence.items()):
            if evidence.memory_id in deleted:
                self._evidence.pop(evidence_id, None)

    async def scan(
        self, scope: Scope | None, statuses: Collection[MemoryStatus]
    ) -> list[tuple[WisdomRecord, list[float]]]:
        return [
            (record, self._embeddings[record.id].tolist())
            for record in self._records.values()
            if (scope is None or record.scope == scope) and record.status in statuses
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
        candidates = await self.list_active(scope)
        if abstraction_level is not None:
            candidates = [
                record for record in candidates if record.abstraction_level == abstraction_level
            ]
        if not candidates:
            return []
        matrix = np.stack([self._embeddings[record.id] for record in candidates])
        similarities = cosine_similarities(matrix, np.asarray(embedding, dtype=np.float32))
        order = np.argsort(-similarities)[:limit]
        return [(candidates[int(i)], float(similarities[i])) for i in order]

    async def text_search(
        self,
        scope: Scope,
        query: str,
        limit: int,
        *,
        abstraction_level: int | None = None,
    ) -> list[tuple[WisdomRecord, float]]:
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        scored: list[tuple[WisdomRecord, float]] = []
        for record in await self.list_active(scope):
            if abstraction_level is not None and record.abstraction_level != abstraction_level:
                continue
            overlap = query_tokens & _tokenize(f"{record.trigger_condition} {record.lesson}")
            if overlap:
                scored.append((record, len(overlap) / len(query_tokens)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    async def add_document(
        self, document: DocumentSource, chunks: Sequence[DocumentChunk]
    ) -> None:
        self._documents[document.id] = document
        for chunk in chunks:
            self._chunks[chunk.id] = chunk

    async def get_document(self, document_id: str) -> DocumentSource | None:
        return self._documents.get(document_id)

    async def list_documents(self, scope: Scope) -> list[DocumentSource]:
        return sorted(
            (doc for doc in self._documents.values() if doc.scope == scope),
            key=lambda doc: (doc.ingested_at, doc.id),
        )

    async def update_document_status(
        self,
        document_id: str,
        status: DocumentStatus,
        *,
        error: str | None = None,
        stats: DocumentProcessingStats | None = None,
    ) -> None:
        document = self._documents.get(document_id)
        if document is None:
            return
        self._documents[document_id] = document.model_copy(
            update={"status": status, "error": error, "stats": stats}
        )

    async def unfinished_documents(self) -> list[DocumentSource]:
        return [doc for doc in self._documents.values() if doc.status in ("pending", "processing")]

    async def list_chunks(self, document_id: str) -> list[DocumentChunk]:
        return sorted(
            (chunk for chunk in self._chunks.values() if chunk.document_id == document_id),
            key=lambda chunk: chunk.ordinal,
        )

    async def get_chunk(self, chunk_id: str) -> DocumentChunk | None:
        return self._chunks.get(chunk_id)

    async def memories_from_document(self, document_id: str) -> list[WisdomRecord]:
        memory_ids = {
            evidence.memory_id
            for evidence in self._evidence.values()
            if evidence.active
            and evidence.origin_kind == "document"
            and evidence.document_id == document_id
        }
        return [
            self._records[memory_id]
            for memory_id in sorted(memory_ids)
            if memory_id in self._records
        ]

    async def attach_evidence(self, evidence: MemoryEvidence) -> None:
        for existing in self._evidence.values():
            if (
                existing.memory_id == evidence.memory_id
                and existing.origin_kind == evidence.origin_kind
                and existing.source_id == evidence.source_id
                and existing.chunk_id == evidence.chunk_id
            ):
                if not existing.active:
                    self._evidence[existing.id] = existing.model_copy(
                        update={"active": True, "withdrawn_at": None}
                    )
                return
        self._evidence[evidence.id] = evidence

    async def list_evidence(
        self, memory_ids: Sequence[str], *, active_only: bool = True
    ) -> list[MemoryEvidence]:
        wanted = set(memory_ids)
        return sorted(
            (
                evidence
                for evidence in self._evidence.values()
                if evidence.memory_id in wanted and (evidence.active or not active_only)
            ),
            key=lambda evidence: (evidence.created_at, evidence.id),
        )

    async def delete_document_evidence(self, document_id: str) -> tuple[list[str], int]:
        affected: set[str] = set()
        removed = 0
        for evidence_id, evidence in list(self._evidence.items()):
            if evidence.document_id == document_id:
                affected.add(evidence.memory_id)
                self._evidence.pop(evidence_id, None)
                removed += 1
        return sorted(affected), removed

    async def delete_document(self, document_id: str) -> None:
        self._documents.pop(document_id, None)
        for chunk_id, chunk in list(self._chunks.items()):
            if chunk.document_id == document_id:
                self._chunks.pop(chunk_id, None)
