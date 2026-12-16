from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from mcp import Client

from marma.documents import CompiledProcedures, ProcedureCandidate
from marma.engine import MarmaEngine
from marma.mcp.server import build_server
from marma.mcp.settings import MarmaMCPSettings
from marma.models import Scope
from marma.stores.memory import InMemoryStore
from tests.fakes import FakeEmbedder, FakeLLM

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = Scope(tenant_id="t1", app_id="app-a")
TRIGGER = "customer requests a refund over $500"
LESSON = "require manager approval before approving the refund"
QUOTE = "Refunds over $500 require manager approval."
TEXT = f"## Refunds\n{QUOTE}"


def make_engine() -> MarmaEngine:
    compiled = CompiledProcedures(
        procedures=[
            ProcedureCandidate(
                trigger_condition=TRIGGER,
                lesson=LESSON,
                tags=["approval"],
                salience=0.8,
                rule_key="refund-approval",
                quote=QUOTE,
                section="Refunds",
            )
        ]
    )
    embedder = FakeEmbedder({TRIGGER: [1.0, 0.0, 0.0], "refund request": [1.0, 0.0, 0.0]})
    return MarmaEngine(
        store=InMemoryStore(),
        llm=FakeLLM(compiled=compiled),
        embedder=embedder,
        clock=lambda: NOW,
    )


@asynccontextmanager
async def client_for(engine: MarmaEngine) -> AsyncIterator[Client]:
    settings = MarmaMCPSettings(tenant_id="t1", app_id="app-a")
    async with Client(build_server(engine, settings=settings)) as client:
        yield client


async def test_mcp_ingest_document_list_recall_and_read_source() -> None:
    engine = make_engine()
    async with client_for(engine) as client:
        ingested = await client.call_tool(
            "ingest_document",
            {
                "title": "Refund Policy",
                "text": TEXT,
                "document_key": "refund-policy",
                "kind": "policy",
            },
        )
        ingest_body = ingested.structured_content
        assert ingest_body["status"] == "scheduled"
        assert "version" not in ingest_body
        document_id = ingest_body["document_id"]

        await engine.wait_for_documents()

        listed = await client.call_tool("list_documents", {})
        list_body = listed.structured_content
        assert list_body["count"] == 1
        summary = list_body["documents"][0]
        assert summary["document_key"] == "refund-policy"
        assert "version" not in summary
        assert summary["kind"] == "policy"
        assert summary["status"] == "ready"
        assert summary["rule_count"] == 1

        recalled = await client.call_tool("recall", {"query": "refund request"})
        recall_body = recalled.structured_content
        contexts = recall_body["context"]
        if isinstance(contexts, list):
            contexts = "\n".join(str(item) for item in contexts)
        assert 'document="Refund Policy"' in contexts
        assert 'section="Refunds"' in contexts
        assert "version=" not in contexts
        assert QUOTE in contexts
        hit = recall_body["hits"][0]
        assert hit["lesson"] == LESSON
        evidence = hit["evidence"][0]
        assert evidence["origin_kind"] == "document"
        assert evidence["document_id"] == document_id
        assert evidence["document_title"] == "Refund Policy"
        assert evidence["quote"] == QUOTE
        chunk_id = evidence["chunk_id"]

        source = await client.call_tool(
            "read_source", {"document_id": document_id, "chunk_id": chunk_id}
        )
        source_body = source.structured_content
        assert source_body["found"] is True
        assert source_body["document"]["id"] == document_id
        assert source_body["chunk"]["id"] == chunk_id
        assert QUOTE in source_body["chunk"]["text"]

        missing = await client.call_tool(
            "read_source", {"document_id": document_id, "chunk_id": "missing"}
        )
        assert missing.structured_content["found"] is False
