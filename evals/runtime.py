"""Build isolated engines for evaluation cases."""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from evals.providers import ProviderBundle
from evals.schema import CaseResult, SeedMemory
from marma.engine import IngestResult, MarmaEngine
from marma.models import (
    Horizon,
    MemoryStatus,
    Scope,
    WisdomRecord,
)
from marma.stores.sqlite import SQLiteStore


def parse_scope(spec: dict[str, str | None]) -> Scope:
    return Scope.model_validate(spec)


def default_clock() -> datetime:
    return datetime(2026, 1, 1, tzinfo=UTC)


class EvalRuntime:
    def __init__(
        self,
        *,
        case_id: str,
        engine: MarmaEngine,
        store: SQLiteStore,
        scope: Scope,
        providers: ProviderBundle,
        clock: datetime,
    ) -> None:
        self.case_id = case_id
        self.engine = engine
        self.store = store
        self.scope = scope
        self.providers = providers
        self.clock = clock
        self.key_to_id: dict[str, str] = {}
        self.id_to_key: dict[str, str] = {}

    async def seed(self, memories: Sequence[SeedMemory]) -> None:
        for memory in memories:
            record_id = memory.key
            scope = parse_scope(memory.scope) if memory.scope is not None else self.scope
            created_at = memory.created_at or self.clock
            record = WisdomRecord(
                id=record_id,
                scope=scope,
                trigger_condition=memory.trigger_condition,
                lesson=memory.lesson,
                tags=list(memory.tags),
                salience=memory.salience,
                horizon=Horizon.LONG_TERM,
                status=MemoryStatus(memory.status),
                created_at=created_at,
                updated_at=created_at,
                expires_at=memory.expires_at,
                abstraction_level=memory.abstraction_level,
            )
            embedding = (await self.providers.embedder.embed([memory.trigger_condition]))[0]
            await self.store.add(record, embedding)
            self.key_to_id[memory.key] = record_id
            self.id_to_key[record_id] = memory.key

    async def remember(self, text: str) -> IngestResult:
        return await self.engine.remember(self.scope, text)

    async def active_records(self) -> list[WisdomRecord]:
        return await self.store.list_active(self.scope)

    async def record_for_key(self, key: str) -> WisdomRecord | None:
        record_id = self.key_to_id.get(key)
        if record_id is None:
            return None
        return await self.store.get(record_id)

    def register_new(self, key: str, record_id: str) -> None:
        self.key_to_id[key] = record_id
        self.id_to_key[record_id] = key

    def keys_for(self, record_ids: Sequence[str]) -> list[str]:
        return [self.id_to_key.get(record_id, record_id) for record_id in record_ids]

    async def close(self) -> None:
        await self.engine.close()


async def create_runtime(
    *,
    case_id: str,
    providers: ProviderBundle,
    scope: dict[str, str | None],
    db_path: Path,
    clock: datetime,
) -> EvalRuntime:
    store = SQLiteStore(
        db_path,
        embedding_model=providers.embedding_model,
        dimensions=providers.embedding_dimensions,
    )
    engine = MarmaEngine(
        store=store,
        llm=providers.llm,
        embedder=providers.embedder,
        clock=lambda: clock,
    )
    return EvalRuntime(
        case_id=case_id,
        engine=engine,
        store=store,
        scope=parse_scope(scope),
        providers=providers,
        clock=clock,
    )


def append_failure(result: CaseResult, message: str) -> None:
    result.failures.append(message)
    result.passed = False
