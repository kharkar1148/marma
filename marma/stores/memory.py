import re
from collections.abc import Collection, Sequence

import numpy as np

from marma.models import MemoryStatus, Scope, WisdomRecord
from marma.vectors import cosine_similarities

_TOKEN_PATTERN = re.compile(r"\w+")


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_PATTERN.findall(text.lower()))


class InMemoryStore:
    def __init__(self) -> None:
        self._records: dict[str, WisdomRecord] = {}
        self._embeddings: dict[str, np.ndarray] = {}

    async def close(self) -> None:
        return None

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
