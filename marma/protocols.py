from collections.abc import Collection, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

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


class MemoryStore(Protocol):
    async def close(self) -> None: ...

    async def add(self, record: WisdomRecord, embedding: Sequence[float]) -> None: ...

    async def get(self, record_id: str) -> WisdomRecord | None: ...

    async def update(
        self, record: WisdomRecord, embedding: Sequence[float] | None = None
    ) -> None: ...

    async def delete(self, record_ids: Sequence[str]) -> None: ...

    async def scan(
        self, scope: Scope | None, statuses: Collection[MemoryStatus]
    ) -> list[tuple[WisdomRecord, list[float]]]: ...

    async def list_active(self, scope: Scope) -> list[WisdomRecord]: ...

    async def vector_search(
        self,
        scope: Scope,
        embedding: Sequence[float],
        limit: int,
        *,
        abstraction_level: int | None = None,
    ) -> list[tuple[WisdomRecord, float]]: ...

    async def text_search(
        self,
        scope: Scope,
        query: str,
        limit: int,
        *,
        abstraction_level: int | None = None,
    ) -> list[tuple[WisdomRecord, float]]: ...


@runtime_checkable
class DocumentStore(Protocol):
    async def add_document(
        self, document: DocumentSource, chunks: Sequence[DocumentChunk]
    ) -> None: ...

    async def get_document(self, document_id: str) -> DocumentSource | None: ...

    async def list_documents(self, scope: Scope) -> list[DocumentSource]: ...

    async def update_document_status(
        self,
        document_id: str,
        status: DocumentStatus,
        *,
        error: str | None = None,
        stats: DocumentProcessingStats | None = None,
    ) -> None: ...

    async def unfinished_documents(self) -> list[DocumentSource]: ...

    async def list_chunks(self, document_id: str) -> list[DocumentChunk]: ...

    async def get_chunk(self, chunk_id: str) -> DocumentChunk | None: ...

    async def memories_from_document(self, document_id: str) -> list[WisdomRecord]: ...

    async def attach_evidence(self, evidence: MemoryEvidence) -> None: ...

    async def list_evidence(
        self, memory_ids: Sequence[str], *, active_only: bool = True
    ) -> list[MemoryEvidence]: ...

    async def delete_document_evidence(self, document_id: str) -> tuple[list[str], int]: ...

    async def delete_document(self, document_id: str) -> None: ...


@runtime_checkable
class TransactionalDocumentStore(MemoryStore, DocumentStore, Protocol):
    def document_transaction(self) -> AbstractAsyncContextManager[None]:
        """Commit document and memory writes together, or roll back on error."""
        ...


class LLMProvider(Protocol):
    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
        max_completion_tokens: int | None = None,
    ) -> T: ...


class EmbeddingProvider(Protocol):
    @property
    def dimensions(self) -> int: ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...
