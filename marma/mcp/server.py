"""MCP server exposing a marma engine as tools.

Run over stdio with ``marma-mcp`` or ``python -m marma.mcp``. One server process
serves one scope, configured with ``MARMA_MCP_*`` environment variables.
"""

import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Literal

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from marma.engine import MarmaEngine
from marma.factory import create_engine
from marma.formatting import format_recall
from marma.mcp.settings import MarmaMCPSettings
from marma.models import DocumentKind, EventPayload, MemoryEvidence, Scope, WisdomRecord

logger = logging.getLogger(__name__)

MAX_RECALL_LIMIT = 20

INSTRUCTIONS = """\
marma is a long-term procedural memory.

- Before acting on a non-trivial task, call `recall` with a description of the current
  situation and use the returned `context` block in your reasoning.
- After an outcome worth reusing, call `remember` for a lesson distilled from what
  happened, or `store_memory` when the user explicitly asks you to remember something.
- Call `advise` when you want a synthesized recommendation built from stored lessons.
- Use `list_memories` to inspect what is stored and `forget` to remove records.
- `recall` includes source citations on document-backed procedures. Use `list_documents`
  and `read_source` to inspect document-backed rules and read their cited source passages.
- Memories are isolated to the scope configured for this server process.
"""


def _clamp_limit(limit: int) -> int:
    return max(1, min(limit, MAX_RECALL_LIMIT))


def _evidence_summary(evidence: MemoryEvidence) -> dict[str, Any]:
    return {
        "origin_kind": evidence.origin_kind,
        "source_id": evidence.source_id,
        "document_id": evidence.document_id,
        "chunk_id": evidence.chunk_id,
        "quote": evidence.quote,
        "section": evidence.section,
        "page": evidence.page,
        "document_title": evidence.document_title,
        "document_version": evidence.document_version,
        "active": evidence.active,
    }


def _record_summary(
    record: WisdomRecord, *, evidence: list[MemoryEvidence] | None = None
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "id": record.id,
        "trigger_condition": record.trigger_condition,
        "lesson": record.lesson,
        "tags": list(record.tags),
        "salience": record.salience,
        "horizon": record.horizon.value,
        "status": record.status.value,
        "reinforcement_count": record.reinforcement_count,
        "rule_key": record.rule_key,
        "created_at": record.created_at.isoformat(),
        "updated_at": record.updated_at.isoformat(),
        "expires_at": record.expires_at.isoformat() if record.expires_at else None,
    }
    if evidence is not None:
        summary["evidence"] = [_evidence_summary(item) for item in evidence if item.active]
    return summary


def _scope(settings: MarmaMCPSettings) -> Scope:
    return settings.scope()


def build_server(
    engine: MarmaEngine | None = None,
    *,
    settings: MarmaMCPSettings | None = None,
) -> MCPServer:
    """Build the MCP server.

    ``engine`` and ``settings`` are injectable for tests. In production both are
    created from the environment when the server starts.
    """
    active_engine = engine if engine is not None else create_engine()
    active_settings = settings if settings is not None else MarmaMCPSettings()

    @asynccontextmanager
    async def lifespan(_server: MCPServer[None]) -> AsyncIterator[None]:
        await active_engine.resume_pending_documents()
        try:
            yield
        finally:
            await active_engine.close()

    mcp: MCPServer = MCPServer("marma", instructions=INSTRUCTIONS, lifespan=lifespan)

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
    async def recall(
        query: str,
        limit: int = 5,
        style: Literal["xml", "markdown"] = "xml",
    ) -> dict[str, Any]:
        """Search long-term memory for lessons relevant to the current situation.

        Returns `context`, ready to paste into a prompt, and the matching records.
        Call this before answering a non-trivial task.
        """
        hits = await active_engine.recall(_scope(active_settings), query, limit=_clamp_limit(limit))
        return {
            "context": format_recall(hits, style=style),
            "hits": [
                {
                    "score": hit.score,
                    "source": hit.source,
                    **_record_summary(hit.record, evidence=hit.evidence),
                }
                for hit in hits
            ],
        }

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
    async def list_memories() -> dict[str, Any]:
        """List the active long-term memories stored for this scope."""
        records = await active_engine.list_memories(_scope(active_settings))
        return {
            "count": len(records),
            "memories": [_record_summary(record) for record in records],
        }

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
    async def advise(situation: str, limit: int = 5) -> dict[str, Any]:
        """Get a recommendation for a situation, synthesized from stored lessons."""
        recommendation = await active_engine.advise(
            _scope(active_settings), situation, limit=_clamp_limit(limit)
        )
        if recommendation is None:
            return {
                "found": False,
                "recommendation": None,
                "steps": [],
                "memory_ids": [],
                "message": "No stored lessons apply to this situation yet.",
            }
        return {"found": True, **recommendation.model_dump()}

    @mcp.tool()
    async def remember(text: str) -> dict[str, Any]:
        """Distill a lesson from text describing something that happened.

        Uses salience filtering, so routine or short text may be skipped. For an
        explicit user request to remember something, prefer `store_memory`.
        """
        result = await active_engine.remember(_scope(active_settings), text)
        return result.model_dump()

    @mcp.tool()
    async def store_memory(
        text: str,
        tags: list[str] | None = None,
        generalize: bool = False,
    ) -> dict[str, Any]:
        """Store a memory the user explicitly asked to keep. Never dropped.

        Text is limited to 500 characters. Set `generalize` to also propose a
        reusable rule derived from the memory.
        """
        record = await active_engine.store_memory(
            _scope(active_settings),
            text,
            tags=tags or (),
            generalize=generalize,
        )
        return _record_summary(record)

    @mcp.tool()
    async def ingest_event(
        event_type: str,
        data: dict[str, str | int | float | bool | None] | None = None,
        title: str | None = None,
        description: str | None = None,
        location: str | None = None,
        attendees: list[str] | None = None,
        occurred_at: str | None = None,
    ) -> dict[str, Any]:
        """Ingest a structured app event through the memory pipeline.

        `occurred_at` is an ISO-8601 timestamp. Routine event types such as
        `heartbeat` are skipped without an LLM call.
        """
        event = EventPayload(
            scope=_scope(active_settings),
            event_type=event_type,
            title=title,
            description=description,
            location=location,
            attendees=attendees or [],
            data=data or {},
            occurred_at=datetime.fromisoformat(occurred_at) if occurred_at else None,
        )
        result = await active_engine.ingest_event(event)
        return result.model_dump()

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
    async def list_documents() -> dict[str, Any]:
        """List the latest known version of each document in this scope."""
        documents = await active_engine.list_documents(_scope(active_settings))
        return {
            "count": len(documents),
            "documents": [document.model_dump(mode="json") for document in documents],
        }

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
    async def read_source(document_id: str, chunk_id: str) -> dict[str, Any]:
        """Read a cited document chunk by document id and chunk id."""
        result = await active_engine.read_source(
            _scope(active_settings), document_id, chunk_id
        )
        if result is None:
            return {"found": False, "document": None, "chunk": None}
        document, chunk = result
        return {
            "found": True,
            "document": document.model_dump(mode="json"),
            "chunk": chunk.model_dump(mode="json"),
        }

    @mcp.tool()
    async def ingest_document(
        title: str,
        text: str,
        document_key: str | None = None,
        kind: str = DocumentKind.SOP.value,
    ) -> dict[str, Any]:
        """Schedule a document version for background procedure extraction.

        Returns immediately with status `scheduled`; poll `list_documents` for the
        document's processing status (`pending`, `processing`, `ready`, or `failed`).
        Re-ingesting changed text under the same `document_key` creates a new version.
        Prefer the CLI for files.
        """
        result = await active_engine.schedule_document(
            _scope(active_settings),
            title=title,
            text=text,
            document_key=document_key,
            kind=DocumentKind(kind.lower()),
        )
        return result.model_dump()

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=True))
    async def forget(record_ids: list[str]) -> dict[str, Any]:
        """Delete memories by id. Only records in this server's scope are removed."""
        ids = [record_id.strip() for record_id in record_ids if record_id.strip()]
        deleted = await active_engine.forget(_scope(active_settings), ids)
        return {"deleted": deleted, "record_ids": ids}

    @mcp.tool()
    async def consolidate() -> dict[str, Any]:
        """Expire, merge near-duplicates, and decay stale memories in this scope."""
        report = await active_engine.consolidate(_scope(active_settings))
        return report.model_dump()

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=True))
    async def prune() -> dict[str, Any]:
        """Remove old expired and superseded memories from this scope."""
        deleted = await active_engine.prune(_scope(active_settings))
        return {"deleted": deleted}

    return mcp


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    build_server().run()
