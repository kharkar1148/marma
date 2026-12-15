from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import pytest
from mcp import Client

from marma.engine import MarmaEngine
from marma.mcp.server import build_server
from marma.mcp.settings import MarmaMCPSettings
from marma.models import ExplicitMemory, Scope, WisdomRecord
from marma.stores.memory import InMemoryStore
from tests.fakes import FakeEmbedder, FakeLLM
from tests.test_engine import candidate, extraction

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = Scope(tenant_id="t1", app_id="app-a")
OTHER_SCOPE = Scope(tenant_id="t1", app_id="app-b")
TRIGGER = "deploy fails on staging"
LESSON = "run migrations before deploying"


def make_engine(
    *,
    explicit: ExplicitMemory | None = None,
    vectors: dict[str, list[float]] | None = None,
    store: InMemoryStore | None = None,
) -> MarmaEngine:
    return MarmaEngine(
        store=store or InMemoryStore(),
        llm=FakeLLM(
            explicit=explicit,
            candidates=extraction(candidate(trigger=TRIGGER, lesson=LESSON)),
        ),
        embedder=FakeEmbedder(
            vectors
            or {
                TRIGGER: [1.0, 0.0, 0.0],
                "deploy is broken": [1.0, 0.0, 0.0],
                "unrelated situation": [0.0, 1.0, 0.0],
            }
        ),
        clock=lambda: NOW,
    )


async def seed(
    store: InMemoryStore,
    *,
    scope: Scope = SCOPE,
    lesson: str = LESSON,
) -> WisdomRecord:
    record = WisdomRecord(
        scope=scope,
        trigger_condition=TRIGGER,
        lesson=lesson,
        salience=0.8,
        created_at=NOW,
        updated_at=NOW,
    )
    await store.add(record, [1.0, 0.0, 0.0])
    return record


@pytest.fixture
def server_settings() -> MarmaMCPSettings:
    return MarmaMCPSettings(tenant_id="t1", app_id="app-a")


@asynccontextmanager
async def client_for(
    settings: MarmaMCPSettings, engine: MarmaEngine | None = None
) -> AsyncIterator[Client]:
    async with Client(build_server(engine or make_engine(), settings=settings)) as client:
        yield client


async def test_lists_tools(server_settings: MarmaMCPSettings) -> None:
    async with client_for(server_settings) as client:
        result = await client.list_tools()
        names = {tool.name for tool in result.tools}
        assert names == {
            "recall",
            "list_memories",
            "advise",
            "remember",
            "store_memory",
            "ingest_event",
            "list_documents",
            "read_source",
            "ingest_document",
            "forget",
            "consolidate",
            "prune",
        }
        descriptions = {tool.name: tool.description or "" for tool in result.tools}
        assert "before answering" in descriptions["recall"].lower()


async def test_store_memory_then_recall(server_settings: MarmaMCPSettings) -> None:
    explicit = ExplicitMemory(trigger_condition=TRIGGER, lesson=LESSON, tags=[], generic=None)
    engine = make_engine(explicit=explicit)
    async with client_for(server_settings, engine) as client:
        stored = await client.call_tool("store_memory", {"text": "deploy broke again"})
        stored_id = stored.structured_content["id"]

        recalled = await client.call_tool("recall", {"query": "deploy is broken"})
        body = recalled.structured_content
        assert LESSON in body["context"]
        assert body["hits"][0]["id"] == stored_id


async def test_remember_skips_short_text(server_settings: MarmaMCPSettings) -> None:
    async with client_for(server_settings) as client:
        result = await client.call_tool("remember", {"text": "ok"})
        assert result.structured_content["skipped_reason"] == "salience"


async def test_advise_without_hits(server_settings: MarmaMCPSettings) -> None:
    async with client_for(server_settings) as client:
        result = await client.call_tool("advise", {"situation": "unrelated situation"})
        body = result.structured_content
        assert body["found"] is False
        assert body["steps"] == []


async def test_list_memories_returns_scope_only(server_settings: MarmaMCPSettings) -> None:
    store = InMemoryStore()
    await seed(store, lesson="mine")
    await seed(store, scope=OTHER_SCOPE, lesson="theirs")
    async with client_for(server_settings, make_engine(store=store)) as client:
        result = await client.call_tool("list_memories", {})
        body = result.structured_content
        assert body["count"] == 1
        assert body["memories"][0]["lesson"] == "mine"


async def test_forget_is_scope_isolated(server_settings: MarmaMCPSettings) -> None:
    store = InMemoryStore()
    mine = await seed(store, lesson="mine")
    theirs = await seed(store, scope=OTHER_SCOPE, lesson="theirs")
    async with client_for(server_settings, make_engine(store=store)) as client:
        result = await client.call_tool("forget", {"record_ids": [mine.id, theirs.id]})
        assert result.structured_content["deleted"] == 1
        assert await store.get(mine.id) is None
        assert await store.get(theirs.id) is not None


def test_scope_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARMA_MCP_TENANT_ID", "tenant-x")
    monkeypatch.setenv("MARMA_MCP_USER_ID", "user-y")
    monkeypatch.setenv("MARMA_MCP_APP_ID", "app-z")
    monkeypatch.setenv("MARMA_MCP_NAMESPACE", "ns")
    settings = MarmaMCPSettings()
    assert settings.scope() == Scope(
        tenant_id="tenant-x", user_id="user-y", app_id="app-z", namespace="ns"
    )
