from collections.abc import Collection, Mapping, Sequence
from typing import Protocol

from pydantic import BaseModel

from marma.models import MemoryStatus, Scope, WisdomRecord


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


class LLMProvider(Protocol):
    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
    ) -> T: ...


class EmbeddingProvider(Protocol):
    @property
    def dimensions(self) -> int: ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...
