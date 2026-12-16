from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel

from marma.documents import (
    ChunkDraft,
    CompiledProcedures,
    ProcedureCandidate,
    chunk_text,
    compile_chunk,
    content_hash,
    normalize_document_text,
)
from marma.engine import MarmaEngine
from marma.formatting import format_recall
from marma.models import (
    DocumentChunk,
    DocumentKind,
    DocumentVersion,
    EventPayload,
    ExplicitMemory,
    Horizon,
    MemoryEvidence,
    MemoryStatus,
    Scope,
    WisdomCandidate,
    WisdomRecord,
)
from marma.reconciliation import (
    ExtractionCandidate,
    ExtractionResult,
    ReconciliationAction,
    ReconciliationDecision,
    ReconciliationPlan,
)
from marma.stores.memory import InMemoryStore
from marma.stores.sqlite import SQLiteStore
from marma.usage import record_llm_usage
from tests.fakes import FakeEmbedder, FakeLLM

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = Scope(tenant_id="t1", app_id="app-a")
OTHER_SCOPE = Scope(tenant_id="t1", app_id="app-b")


class SequenceLLM:
    def __init__(self, responses: Sequence[BaseModel] = ()) -> None:
        self._responses = list(responses)
        self.calls: list[type[BaseModel]] = []

    def enqueue(self, *responses: BaseModel) -> None:
        self._responses.extend(responses)

    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
    ) -> T:
        self.calls.append(response_model)
        if not self._responses:
            raise AssertionError(f"no scripted response for {response_model.__name__}")
        response = self._responses.pop(0)
        if not isinstance(response, response_model):
            raise AssertionError(
                f"expected {response_model.__name__}, got {type(response).__name__}"
            )
        return response


class TokenReportingLLM(SequenceLLM):
    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
    ) -> T:
        response = await super().extract(
            messages=messages, response_model=response_model
        )
        record_llm_usage(prompt_tokens=10, completion_tokens=5)
        return response


class MappedEmbedder:
    dimensions = 32

    def __init__(self, mapping: Mapping[str, int]) -> None:
        self._mapping = dict(mapping)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            axis = self._mapping.get(text)
            if axis is not None:
                vector[axis] = 1.0
            vectors.append(vector)
        return vectors


def procedure(
    *,
    trigger: str,
    lesson: str,
    quote: str,
    rule_key: str | None = None,
    section: str | None = None,
    tags: Sequence[str] = (),
    salience: float = 0.8,
) -> ProcedureCandidate:
    return ProcedureCandidate(
        trigger_condition=trigger,
        lesson=lesson,
        tags=list(tags),
        salience=salience,
        rule_key=rule_key,
        quote=quote,
        section=section,
    )


def compiled(*procedures: ProcedureCandidate) -> CompiledProcedures:
    return CompiledProcedures(procedures=list(procedures))


def noop(target_id: str) -> ReconciliationPlan:
    return ReconciliationPlan(
        decisions=[
            ReconciliationDecision(
                candidate_index=0, action=ReconciliationAction.NOOP, target_id=target_id
            )
        ]
    )


def make_engine(
    *,
    llm: SequenceLLM,
    mapping: Mapping[str, int],
    store: InMemoryStore | None = None,
) -> MarmaEngine:
    return MarmaEngine(
        store=store or InMemoryStore(),
        llm=llm,
        embedder=MappedEmbedder(mapping),
        clock=lambda: NOW,
    )


# --- chunking and compiler -------------------------------------------------


def test_chunk_text_splits_on_markdown_headings() -> None:
    text = (
        "# Intro\nWelcome to the handbook.\n\n"
        "## Refunds\nRefunds over $500 require manager approval.\n\n"
        "## Shipping\nShip within two days.\n"
    )
    drafts = chunk_text(text)
    sections = [draft.section for draft in drafts]
    assert sections == ["Intro", "Refunds", "Shipping"]
    assert "Refunds over $500 require manager approval." in drafts[1].text
    assert "## Refunds" not in drafts[1].text


def test_chunk_text_hard_splits_long_section_with_overlap() -> None:
    long_text = "a" * 2500
    drafts = chunk_text(f"## Big\n{long_text}", max_chars=1000, overlap=100)
    assert len(drafts) >= 3
    assert all(draft.section == "Big" for draft in drafts)
    assert all(len(draft.text) <= 1000 for draft in drafts)
    assert drafts[1].text.startswith(drafts[0].text[-100:])


def test_normalize_document_text_hash_ignores_trailing_space_and_crlf() -> None:
    first = normalize_document_text("## Rule\r\nRefunds over $500.   \r\n")
    second = normalize_document_text("## Rule\nRefunds over $500.\n")
    assert first == second
    assert content_hash(first) == content_hash(second)


async def test_compile_chunk_validates_quotes_and_normalizes_whitespace() -> None:
    chunk = ChunkDraft(
        text="Refunds over\n$500 require manager approval.\n\nShipping takes two days.",
        section="Refunds",
    )
    llm = FakeLLM(
        compiled=compiled(
            procedure(
                trigger="customer asks for a refund over $500",
                lesson="require manager approval",
                quote="Refunds over $500 require manager approval.",
                rule_key="refund-approval",
                tags=["approval", "not-a-tag"],
            ),
            procedure(
                trigger="fake rule",
                lesson="do not keep",
                quote="this quote is not in the passage",
                rule_key="fake",
            ),
            procedure(
                trigger="customer asks for a refund over $500",
                lesson="duplicate",
                quote="Refunds over $500 require manager approval.",
                rule_key="refund-approval",
            ),
        )
    )
    candidates = await compile_chunk(
        llm,
        title="Refund Policy",
        kind=DocumentKind.POLICY,
        chunk=chunk,
        existing_rules=[],
        allowed_tags=("approval",),
    )
    assert len(candidates) == 1
    kept = candidates[0]
    assert kept.rule_key == "refund-approval"
    assert kept.quote == "Refunds over $500 require manager approval."
    assert kept.section == "Refunds"
    prompt = "\n".join(message["content"] for message in llm.messages[0])
    assert "Refund Policy" in prompt
    assert "policy" in prompt


# --- document ingestion ----------------------------------------------------


async def test_ingest_document_creates_cited_procedures_and_is_recallable() -> None:
    llm = SequenceLLM(
        [
            compiled(
                procedure(
                    trigger="customer requests a refund over $500",
                    lesson="require manager approval before approving the refund",
                    quote="Refunds over $500 require manager approval.",
                    rule_key="refund-approval",
                    section="Refunds",
                    tags=["work"],
                )
            )
        ]
    )
    engine = make_engine(
        llm=llm,
        mapping={"customer requests a refund over $500": 0, "refund request": 0},
    )
    text = "## Refunds\nRefunds over $500 require manager approval."
    result = await engine.ingest_document(
        SCOPE,
        title="Refund Policy",
        text=text,
        document_key="refund-policy",
        kind=DocumentKind.POLICY,
    )
    assert result.status == "ingested"
    assert result.version == 1
    assert result.document_key == "refund-policy"
    assert len(result.created) == 1

    records = await engine.list_memories(SCOPE)
    assert len(records) == 1
    record = records[0]
    assert record.rule_key == "refund-approval"
    assert record.tags == ["work"]

    chunks = await engine.list_document_chunks(SCOPE, result.document_id)
    assert len(chunks) == 1
    evidence = await engine._require_documents().list_evidence([record.id])
    assert len(evidence) == 1
    item = evidence[0]
    assert item.origin_kind == "document"
    assert item.document_id == result.document_id
    assert item.chunk_id == chunks[0].id
    assert item.quote is not None and item.quote in chunks[0].text
    assert item.document_title == "Refund Policy"
    assert item.document_version == 1
    assert item.section == "Refunds"

    hits = await engine.recall(SCOPE, "refund request")
    assert len(hits) == 1
    assert hits[0].record.id == record.id
    assert hits[0].evidence[0].quote == "Refunds over $500 require manager approval."


async def test_schedule_document_returns_before_processing_and_runs_in_background() -> None:
    llm = TokenReportingLLM(
        [
            compiled(
                procedure(
                    trigger="customer requests a refund over $500",
                    lesson="require manager approval before approving the refund",
                    quote="Refunds over $500 require manager approval.",
                    rule_key="refund-approval",
                    section="Refunds",
                )
            )
        ]
    )
    engine = make_engine(
        llm=llm,
        mapping={"customer requests a refund over $500": 0, "refund request": 0},
    )
    text = "## Refunds\nRefunds over $500 require manager approval."
    result = await engine.schedule_document(
        SCOPE,
        title="Refund Policy",
        text=text,
        document_key="refund-policy",
        kind=DocumentKind.POLICY,
    )
    assert result.status == "scheduled"
    assert result.version == 1
    assert llm.calls == []
    staged_doc = await engine.get_document(SCOPE, result.document_id)
    assert staged_doc is not None
    assert staged_doc.status == "pending"

    await engine.wait_for_documents()

    document = await engine.get_document(SCOPE, result.document_id)
    assert document is not None
    assert document.status == "ready"
    assert document.error is None
    assert document.stats is not None
    assert document.stats.chunks_total == 1
    assert document.stats.chunks_processed == 1
    assert document.stats.procedures_extracted == 1
    assert document.stats.llm_calls == 1
    assert document.stats.prompt_tokens == 10
    assert document.stats.completion_tokens == 5
    assert document.stats.total_tokens == 15
    assert document.stats.embedding_calls == 1
    assert document.stats.embedded_texts == 1
    assert document.stats.duration_seconds >= 0.0
    records = await engine.list_memories(SCOPE)
    assert len(records) == 1
    summaries = await engine.list_documents(SCOPE)
    assert summaries[0].status == "ready"
    assert summaries[0].rule_count == 1
    assert summaries[0].stats == document.stats

    again = await engine.schedule_document(
        SCOPE, title="Refund Policy", text=text, document_key="refund-policy"
    )
    assert again.status == "unchanged"
    await engine.close()


async def test_background_document_failure_is_recorded_and_retry_creates_new_version() -> None:
    llm = SequenceLLM()
    engine = make_engine(
        llm=llm,
        mapping={"customer requests a refund over $500": 0},
    )
    text = "## Refunds\nRefunds over $500 require manager approval."
    scheduled = await engine.schedule_document(
        SCOPE, title="Refund Policy", text=text, document_key="refund-policy"
    )
    await engine.wait_for_documents()

    failed = await engine.get_document(SCOPE, scheduled.document_id)
    assert failed is not None
    assert failed.status == "failed"
    assert failed.error is not None
    assert "no scripted response" in failed.error
    assert await engine.list_memories(SCOPE) == []

    llm.enqueue(
        compiled(
            procedure(
                trigger="customer requests a refund over $500",
                lesson="require manager approval before approving the refund",
                quote="Refunds over $500 require manager approval.",
                rule_key="refund-approval",
            )
        )
    )
    retry = await engine.ingest_document(
        SCOPE, title="Refund Policy", text=text, document_key="refund-policy"
    )
    assert retry.status == "ingested"
    assert retry.version == 2
    ready = await engine.get_document(SCOPE, retry.document_id)
    assert ready is not None
    assert ready.status == "ready"
    await engine.close()


async def test_resume_pending_document_processes_it_and_marks_interrupted_failed() -> None:
    store = InMemoryStore()
    pending_text = "Rule A applies to trigger a."
    pending = DocumentVersion(
        scope=SCOPE,
        document_key="pending-doc",
        title="Pending",
        kind=DocumentKind.SOP,
        version=1,
        content_hash=content_hash(normalize_document_text(pending_text)),
        ingested_at=NOW,
        status="pending",
    )
    await store.add_document(
        pending,
        [
            DocumentChunk(
                document_id=pending.id,
                ordinal=0,
                text=pending_text,
                section=None,
            )
        ],
    )
    interrupted = DocumentVersion(
        scope=SCOPE,
        document_key="interrupted-doc",
        title="Interrupted",
        kind=DocumentKind.SOP,
        version=1,
        content_hash=content_hash("interrupted"),
        ingested_at=NOW,
        status="processing",
    )
    await store.add_document(interrupted, [])

    llm = SequenceLLM(
        [
            compiled(
                procedure(
                    trigger="trigger a",
                    lesson="do A",
                    quote="Rule A applies",
                    rule_key="rule-a",
                )
            )
        ]
    )
    engine = make_engine(llm=llm, mapping={"trigger a": 0}, store=store)
    assert await engine.resume_pending_documents() == 1
    await engine.wait_for_documents()

    resumed = await engine.get_document(SCOPE, pending.id)
    assert resumed is not None
    assert resumed.status == "ready"
    failed = await engine.get_document(SCOPE, interrupted.id)
    assert failed is not None
    assert failed.status == "failed"
    assert failed.error is not None
    assert "interrupted" in failed.error
    assert len(await engine.list_memories(SCOPE)) == 1
    await engine.close()


async def test_identical_document_is_unchanged_and_writes_nothing() -> None:
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping={"trigger a": 0})
    text = "## Rules\nRule A applies to trigger a."
    llm.enqueue(
        compiled(
            procedure(trigger="trigger a", lesson="do A", quote="Rule A applies", rule_key="a")
        )
    )
    first = await engine.ingest_document(SCOPE, title="Doc", text=text, document_key="doc")
    calls_after_first = len(llm.calls)
    documents_before = await engine.list_documents(SCOPE)

    second = await engine.ingest_document(SCOPE, title="Doc", text=text, document_key="doc")
    assert first.status == "ingested"
    assert second.status == "unchanged"
    assert second.version == 1
    assert second.document_id == first.document_id
    assert len(llm.calls) == calls_after_first
    assert await engine.list_documents(SCOPE) == documents_before


async def test_v2_noop_supersedes_and_retires_rules() -> None:
    mapping = {
        "trigger a": 0,
        "trigger b": 1,
        "trigger c": 2,
        "ask about a": 0,
        "ask about b": 1,
    }
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping=mapping)
    v1_text = (
        "Rule A applies to trigger a.\n\n"
        "Rule B is old for trigger b.\n\n"
        "Rule C applies to trigger c."
    )
    llm.enqueue(
        compiled(
            procedure(
                trigger="trigger a",
                lesson="do A",
                quote="Rule A applies to trigger a.",
                rule_key="rule-a",
                section="A",
            ),
            procedure(
                trigger="trigger b",
                lesson="do B old",
                quote="Rule B is old for trigger b.",
                rule_key="rule-b",
                section="B",
            ),
            procedure(
                trigger="trigger c",
                lesson="do C",
                quote="Rule C applies to trigger c.",
                rule_key="rule-c",
                section="C",
            ),
        )
    )
    v1 = await engine.ingest_document(
        SCOPE, title="Handbook", text=v1_text, document_key="handbook"
    )
    assert len(v1.created) == 3
    records_v1 = {record.rule_key: record for record in await engine.list_memories(SCOPE)}
    old_a = records_v1["rule-a"]
    old_b = records_v1["rule-b"]
    old_c = records_v1["rule-c"]

    v2_text = (
        "Rule A applies to trigger a.\n\n"
        "Rule B is new for trigger b."
    )
    llm.enqueue(
        compiled(
            procedure(
                trigger="trigger a",
                lesson="do A",
                quote="Rule A applies to trigger a.",
                rule_key="rule-a",
                section="A",
            ),
            procedure(
                trigger="trigger b",
                lesson="do B new",
                quote="Rule B is new for trigger b.",
                rule_key="rule-b",
                section="B",
            ),
        )
    )
    v2 = await engine.ingest_document(
        SCOPE, title="Handbook", text=v2_text, document_key="handbook"
    )
    assert v2.version == 2
    assert v2.status == "ingested"
    assert v2.unchanged == [old_a.id]
    assert len(v2.created) == 1
    assert v2.superseded == [old_b.id]
    assert v2.retired == [old_c.id]

    documents = engine._require_documents()
    records_v2 = await engine.list_memories(SCOPE)
    active_by_key = {record.rule_key: record for record in records_v2}
    assert set(active_by_key) == {"rule-a", "rule-b"}
    assert active_by_key["rule-a"].id == old_a.id
    assert active_by_key["rule-b"].lesson == "do B new"
    new_b_id = active_by_key["rule-b"].id
    assert new_b_id != old_b.id

    old_b_stored = await engine._store.get(old_b.id)
    assert old_b_stored is not None
    assert old_b_stored.status == MemoryStatus.SUPERSEDED
    assert any(
        link.type.value == "superseded_by" and link.memory_id == new_b_id
        for link in old_b_stored.links
    )
    old_c_stored = await engine._store.get(old_c.id)
    assert old_c_stored is not None
    assert old_c_stored.status == MemoryStatus.RETIRED
    assert old_c_stored.retirement_reason == "no_active_supporting_evidence"

    old_a_evidence = await documents.list_evidence([old_a.id], active_only=False)
    assert sorted(item.active for item in old_a_evidence) == [False, True]
    assert {item.document_version for item in old_a_evidence if item.active} == {2}
    new_b_evidence = await documents.list_evidence([new_b_id])
    assert len(new_b_evidence) == 1
    assert new_b_evidence[0].document_version == 2
    assert new_b_evidence[0].quote == "Rule B is new for trigger b."
    assert await documents.list_evidence([old_c.id]) == []

    hits = await engine.recall(SCOPE, "ask about b")
    hit_ids = [hit.record.id for hit in hits]
    assert new_b_id in hit_ids
    assert old_b.id not in hit_ids
    assert old_c.id not in hit_ids
    assert all("do B old" not in hit.record.lesson for hit in hits)

    summaries = await engine.list_documents(SCOPE)
    assert len(summaries) == 1
    assert summaries[0].document_id == v2.document_id
    assert summaries[0].version == 2
    assert summaries[0].rule_count == 2


async def test_e2e_refund_policy_v1_to_v2_citations() -> None:
    trigger = "customer requests a refund"
    mapping = {trigger: 0, "refund request": 0}
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping=mapping)
    v1_quote = "Refunds over $500 require manager approval."
    llm.enqueue(
        compiled(
            procedure(
                trigger=trigger,
                lesson="require manager approval for refunds over $500",
                quote=v1_quote,
                rule_key="refund-approval",
                section="Refunds",
            )
        )
    )
    v1 = await engine.ingest_document(
        SCOPE,
        title="Refund Policy",
        text=f"## Refunds\n{v1_quote}",
        document_key="refund-policy",
        kind=DocumentKind.POLICY,
    )
    hits_v1 = await engine.recall(SCOPE, "refund request")
    assert len(hits_v1) == 1
    xml_v1 = format_recall(hits_v1)
    assert 'document="Refund Policy"' in xml_v1
    assert 'version="1"' in xml_v1
    assert "$500" in xml_v1

    v2_quote = "Refunds over $1000 require manager approval."
    llm.enqueue(
        compiled(
            procedure(
                trigger=trigger,
                lesson="require manager approval for refunds over $1000",
                quote=v2_quote,
                rule_key="refund-approval",
                section="Refunds",
            )
        )
    )
    v2 = await engine.ingest_document(
        SCOPE,
        title="Refund Policy",
        text=f"## Refunds\n{v2_quote}",
        document_key="refund-policy",
        kind=DocumentKind.POLICY,
    )
    assert v2.superseded == v1.created
    assert len(v2.created) == 1
    hits_v2 = await engine.recall(SCOPE, "refund request")
    assert len(hits_v2) == 1
    assert hits_v2[0].record.id == v2.created[0]
    xml_v2 = format_recall(hits_v2)
    assert "$1000" in xml_v2
    assert "$500" not in xml_v2
    assert 'version="2"' in xml_v2
    markdown_v2 = format_recall(hits_v2, style="markdown")
    assert "Refund Policy §Refunds (v2)" in markdown_v2


async def test_empty_v2_withdraws_all_old_evidence_and_retires_rules() -> None:
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping={"trigger a": 0})
    llm.enqueue(
        compiled(
            procedure(
                trigger="trigger a",
                lesson="do A",
                quote="Rule A applies to trigger a.",
                rule_key="rule-a",
            )
        )
    )
    v1 = await engine.ingest_document(
        SCOPE,
        title="Doc",
        text="## A\nRule A applies to trigger a.",
        document_key="doc",
    )
    record_id = v1.created[0]

    llm.enqueue(compiled())
    v2 = await engine.ingest_document(
        SCOPE,
        title="Doc",
        text="## Archive\nThis document no longer contains procedures.",
        document_key="doc",
    )
    assert v2.version == 2
    assert v2.status == "empty"
    assert v2.retired == [record_id]
    record = await engine._store.get(record_id)
    assert record is not None
    assert record.status == MemoryStatus.RETIRED
    assert record.retirement_reason == "no_active_supporting_evidence"
    evidence = await engine._require_documents().list_evidence([record_id], active_only=False)
    assert len(evidence) == 1
    assert evidence[0].active is False
    assert evidence[0].withdrawn_at is not None
    assert await engine.recall(SCOPE, "trigger a") == []


async def test_document_with_different_key_is_independent() -> None:
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping={"trigger a": 0, "trigger z": 1})
    llm.enqueue(
        compiled(
            procedure(
                trigger="trigger a",
                lesson="do A",
                quote="Rule A applies.",
                rule_key="rule-a",
            )
        )
    )
    first = await engine.ingest_document(
        SCOPE,
        title="Doc One",
        text="Rule A applies.",
        document_key="doc-one",
    )
    llm.enqueue(
        compiled(
            procedure(
                trigger="trigger z",
                lesson="do Z",
                quote="Rule Z applies.",
                rule_key="rule-z",
            )
        )
    )
    second = await engine.ingest_document(
        SCOPE,
        title="Doc Two",
        text="Rule Z applies.",
        document_key="doc-two",
    )
    assert first.document_key != second.document_key
    assert second.version == 1
    documents = engine._require_documents()
    assert len(await documents.list_evidence(first.created)) == 1
    assert len(await engine.list_memories(SCOPE)) == 2


async def test_document_retirement_keeps_manual_and_legacy_support() -> None:
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping={"trigger a": 0})
    manual_ids = await engine.import_memories(SCOPE, [("trigger a", "manual lesson")])
    manual_id = manual_ids[0]
    documents = engine._require_documents()

    llm.enqueue(
        compiled(
            procedure(
                trigger="trigger a",
                lesson="manual lesson",
                quote="Rule A applies to trigger a.",
                rule_key="rule-a",
            )
        ),
        noop(manual_id),
    )
    v1 = await engine.ingest_document(
        SCOPE,
        title="Doc",
        text="Rule A applies to trigger a.",
        document_key="doc",
    )
    assert v1.unchanged == [manual_id]
    active_origins = {
        item.origin_kind for item in await documents.list_evidence([manual_id])
    }
    assert active_origins == {"manual", "document"}

    llm.enqueue(compiled())
    v2 = await engine.ingest_document(
        SCOPE,
        title="Doc",
        text="No more procedures.",
        document_key="doc",
    )
    assert v2.retired == []
    manual = await engine._store.get(manual_id)
    assert manual is not None
    assert manual.status == MemoryStatus.ACTIVE
    active_origins = {
        item.origin_kind for item in await documents.list_evidence([manual_id])
    }
    assert active_origins == {"manual"}


async def test_document_retirement_keeps_legacy_memory_without_evidence() -> None:
    store = InMemoryStore()
    legacy = WisdomRecord(
        scope=SCOPE,
        trigger_condition="trigger a",
        lesson="legacy lesson",
        salience=0.7,
        horizon=Horizon.LONG_TERM,
        created_at=NOW,
        updated_at=NOW,
    )
    await store.add(legacy, [1.0] + [0.0] * 31)
    llm = SequenceLLM()
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=MappedEmbedder({"trigger a": 0}),
        clock=lambda: NOW,
    )
    llm.enqueue(
        compiled(
            procedure(
                trigger="trigger a",
                lesson="legacy lesson",
                quote="Rule A applies.",
                rule_key="rule-a",
            )
        ),
        noop(legacy.id),
    )
    v1 = await engine.ingest_document(
        SCOPE,
        title="Doc",
        text="Rule A applies.",
        document_key="doc",
    )
    assert v1.unchanged == [legacy.id]
    evidence = await engine._require_documents().list_evidence([legacy.id])
    assert {item.origin_kind for item in evidence} == {"legacy", "document"}

    llm.enqueue(compiled())
    v2 = await engine.ingest_document(
        SCOPE,
        title="Doc",
        text="No procedures.",
        document_key="doc",
    )
    assert v2.retired == []
    stored = await store.get(legacy.id)
    assert stored is not None
    assert stored.status == MemoryStatus.ACTIVE


async def test_unmatched_legacy_memory_is_untouched_by_document_changes() -> None:
    store = InMemoryStore()
    legacy = WisdomRecord(
        scope=SCOPE,
        trigger_condition="unrelated trigger",
        lesson="legacy lesson",
        salience=0.7,
        horizon=Horizon.LONG_TERM,
        created_at=NOW,
        updated_at=NOW,
    )
    await store.add(legacy, [0.0, 1.0] + [0.0] * 30)
    llm = SequenceLLM()
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=MappedEmbedder({"trigger a": 0}),
        clock=lambda: NOW,
    )
    llm.enqueue(
        compiled(
            procedure(
                trigger="trigger a",
                lesson="do A",
                quote="Rule A applies.",
                rule_key="rule-a",
            )
        )
    )
    await engine.ingest_document(SCOPE, title="Doc", text="Rule A applies.", document_key="doc")
    llm.enqueue(compiled())
    await engine.ingest_document(SCOPE, title="Doc", text="Nothing left.", document_key="doc")
    stored = await store.get(legacy.id)
    assert stored is not None
    assert stored.status == MemoryStatus.ACTIVE


async def test_two_documents_share_support_and_removing_one_keeps_rule() -> None:
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping={"trigger a": 0})
    documents = engine._require_documents()
    llm.enqueue(
        compiled(
            procedure(
                trigger="trigger a",
                lesson="do A",
                quote="Rule A applies.",
                rule_key="rule-a",
            )
        )
    )
    doc_a = await engine.ingest_document(
        SCOPE,
        title="Doc A",
        text="Rule A applies.",
        document_key="doc-a",
    )
    record_id = doc_a.created[0]

    llm.enqueue(
        compiled(
            procedure(
                trigger="trigger a",
                lesson="do A",
                quote="Rule A is required.",
                rule_key="rule-a-other",
            )
        ),
        noop(record_id),
    )
    doc_b = await engine.ingest_document(
        SCOPE,
        title="Doc B",
        text="Rule A is required.",
        document_key="doc-b",
    )
    assert doc_b.unchanged == [record_id]
    assert len(await documents.list_evidence([record_id])) == 2

    # v2 of doc B has no rules: only doc B's evidence is withdrawn.
    llm.enqueue(compiled())
    doc_b_v2 = await engine.ingest_document(
        SCOPE,
        title="Doc B",
        text="No procedures remain.",
        document_key="doc-b",
    )
    assert doc_b_v2.retired == []
    record = await engine._store.get(record_id)
    assert record is not None
    assert record.status == MemoryStatus.ACTIVE
    active = await documents.list_evidence([record_id])
    assert len(active) == 1
    assert active[0].document_id == doc_a.document_id

    # Removing doc A deletes the document-only record when no active evidence remains.
    forgotten = await engine.forget_document(SCOPE, doc_a.document_id)
    assert forgotten.memories_deleted == 1
    assert forgotten.evidence_removed == 1
    assert await engine._store.get(record_id) is None
    assert await engine.get_document(SCOPE, doc_a.document_id) is None


async def test_forget_document_deletes_sole_rules_and_chunks() -> None:
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping={"trigger a": 0})
    llm.enqueue(
        compiled(
            procedure(
                trigger="trigger a",
                lesson="do A",
                quote="Rule A applies.",
                rule_key="rule-a",
            )
        )
    )
    result = await engine.ingest_document(
        SCOPE,
        title="Doc",
        text="Rule A applies.",
        document_key="doc",
    )
    document_id = result.document_id
    chunks = await engine.list_document_chunks(SCOPE, document_id)
    assert chunks

    forgotten = await engine.forget_document(SCOPE, document_id)
    assert forgotten.memories_deleted == 1
    assert forgotten.evidence_removed == 1
    assert await engine.get_document(SCOPE, document_id) is None
    assert await engine.list_document_chunks(SCOPE, document_id) == []
    assert await engine._require_documents().get_chunk(chunks[0].id) is None
    assert await engine._store.get(result.created[0]) is None
    assert await engine.read_source(SCOPE, document_id, chunks[0].id) is None


async def test_document_apis_respect_scope() -> None:
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping={"trigger a": 0})
    llm.enqueue(
        compiled(
            procedure(
                trigger="trigger a",
                lesson="do A",
                quote="Rule A applies.",
                rule_key="rule-a",
            )
        )
    )
    result = await engine.ingest_document(
        SCOPE,
        title="Doc",
        text="Rule A applies.",
        document_key="doc",
    )
    chunk = (await engine.list_document_chunks(SCOPE, result.document_id))[0]
    assert await engine.get_document(OTHER_SCOPE, result.document_id) is None
    assert await engine.list_documents(OTHER_SCOPE) == []
    assert await engine.read_source(OTHER_SCOPE, result.document_id, chunk.id) is None
    assert await engine.read_source(SCOPE, result.document_id, "wrong-chunk") is None
    forgot = await engine.forget_document(OTHER_SCOPE, result.document_id)
    assert forgot.memories_deleted == 0
    assert forgot.evidence_removed == 0
    assert await engine.get_document(SCOPE, result.document_id) is not None
    found = await engine.read_source(SCOPE, result.document_id, chunk.id)
    assert found is not None
    document, found_chunk = found
    assert document.id == result.document_id
    assert found_chunk.text == chunk.text


async def test_existing_ingestion_paths_attach_evidence() -> None:
    scope = SCOPE
    trigger = "deploy fails on staging"
    lesson = "run migrations before deploying"
    candidate = WisdomCandidate(
        trigger_condition=trigger, lesson=lesson, salience=0.8
    )
    extraction = ExtractionResult(
        candidates=[ExtractionCandidate(specific=candidate, generic=None)]
    )

    remember_engine = MarmaEngine(
        store=InMemoryStore(),
        llm=FakeLLM(candidates=extraction),
        embedder=FakeEmbedder({trigger: [1.0, 0.0, 0.0]}),
        clock=lambda: NOW,
    )
    remember_result = await remember_engine.remember(
        scope, "The staging deploy failed again after the migration step ran."
    )
    assert remember_result.added
    remember_evidence = await remember_engine._require_documents().list_evidence(
        remember_result.added
    )
    assert [(item.origin_kind, item.source_id) for item in remember_evidence][0][0] == "experience"
    assert remember_evidence[0].source_id

    event_engine = MarmaEngine(
        store=InMemoryStore(),
        llm=FakeLLM(candidates=extraction),
        embedder=FakeEmbedder({trigger: [1.0, 0.0, 0.0]}),
        clock=lambda: NOW,
    )
    event_result = await event_engine.ingest_event(
        EventPayload(
            scope=scope,
            event_type="deploy",
            title="Staging deploy failed after migration step ran",
            description="The staging deploy failed again.",
        )
    )
    assert event_result.added
    event_evidence = await event_engine._require_documents().list_evidence(event_result.added)
    assert event_evidence[0].origin_kind == "event"

    manual_engine = MarmaEngine(
        store=InMemoryStore(),
        llm=FakeLLM(
            explicit=ExplicitMemory(
                trigger_condition=trigger,
                lesson=lesson,
                tags=[],
                generic=None,
            )
        ),
        embedder=FakeEmbedder({trigger: [1.0, 0.0, 0.0]}),
        clock=lambda: NOW,
    )
    record = await manual_engine.store_memory(scope, "Remember to run migrations first.")
    manual_evidence = await manual_engine._require_documents().list_evidence([record.id])
    assert manual_evidence[0].origin_kind == "manual"


# --- store-level behavior (InMemoryStore and SQLiteStore) ------------------


async def _exercise_document_store(store: InMemoryStore | SQLiteStore) -> None:
    scope = SCOPE
    record = WisdomRecord(
        scope=scope,
        trigger_condition="trigger",
        lesson="lesson",
        salience=0.8,
        horizon=Horizon.LONG_TERM,
        created_at=NOW,
        updated_at=NOW,
    )
    await store.add(record, [1.0, 0.0])
    document = DocumentVersion(
        scope=scope,
        document_key="doc",
        title="Doc",
        kind=DocumentKind.SOP,
        version=1,
        content_hash="hash-1",
        ingested_at=NOW,
    )
    chunks = [
        DocumentChunk(document_id=document.id, ordinal=1, text="second", section="B"),
        DocumentChunk(document_id=document.id, ordinal=0, text="first", section="A"),
    ]
    await store.add_document(document, chunks)
    assert await store.get_document(document.id) == document
    assert await store.latest_document(scope, "doc") == document
    assert await store.latest_document(OTHER_SCOPE, "doc") is None
    assert await store.find_document_by_hash(scope, "doc", "hash-1") == document
    assert await store.find_document_by_hash(scope, "doc", "missing") is None
    assert await store.list_documents(scope) == [document]
    stored_chunks = await store.list_chunks(document.id)
    assert [chunk.ordinal for chunk in stored_chunks] == [0, 1]
    assert await store.get_chunk(stored_chunks[0].id) == stored_chunks[0]

    evidence = MemoryEvidence(
        memory_id=record.id,
        origin_kind="document",
        source_id=document.id,
        document_id=document.id,
        chunk_id=stored_chunks[0].id,
        quote="first",
        section="A",
        document_title="Doc",
        document_version=1,
        created_at=NOW,
    )
    await store.attach_evidence(evidence)
    await store.attach_evidence(evidence.model_copy(update={"id": "different-id"}))
    active = await store.list_evidence([record.id])
    assert len(active) == 1
    assert active[0].quote == "first"

    manual = MemoryEvidence(
        memory_id=record.id,
        origin_kind="manual",
        source_id="manual-1",
        created_at=NOW,
    )
    await store.attach_evidence(manual)
    await store.attach_evidence(manual.model_copy(update={"id": "manual-duplicate"}))
    assert len(await store.list_evidence([record.id])) == 2

    from_document = await store.memories_from_document(document.id)
    assert [item.id for item in from_document] == [record.id]
    affected = await store.withdraw_document_evidence(document.id)
    assert affected == [record.id]
    assert await store.memories_from_document(document.id) == []
    all_evidence = await store.list_evidence([record.id], active_only=False)
    doc_row = next(item for item in all_evidence if item.origin_kind == "document")
    assert doc_row.active is False
    assert doc_row.withdrawn_at is not None

    affected_ids, removed = await store.delete_document_evidence(document.id)
    assert affected_ids == [record.id]
    assert removed == 1
    remaining = await store.list_evidence([record.id], active_only=False)
    assert [item.origin_kind for item in remaining] == ["manual"]

    # delete cascades evidence for deleted memories.
    await store.delete([record.id])
    assert await store.list_evidence([record.id], active_only=False) == []

    await store.delete_document(document.id)
    assert await store.get_document(document.id) is None
    assert await store.list_chunks(document.id) == []


async def test_document_store_behavior_in_memory() -> None:
    await _exercise_document_store(InMemoryStore())


async def test_document_store_behavior_sqlite(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "documents.db", embedding_model="m1", dimensions=2)
    try:
        await _exercise_document_store(store)
    finally:
        await store.close()


@pytest.mark.parametrize("scope", [SCOPE, OTHER_SCOPE])
async def test_document_store_scope_isolation_sqlite(tmp_path: Path, scope: Scope) -> None:
    store = SQLiteStore(tmp_path / "scoped.db", embedding_model="m1", dimensions=2)
    try:
        document = DocumentVersion(
            scope=scope,
            document_key="doc",
            title="Doc",
            kind=DocumentKind.SOP,
            version=1,
            content_hash="hash",
            ingested_at=NOW,
        )
        await store.add_document(document, [])
        other = OTHER_SCOPE if scope == SCOPE else SCOPE
        assert await store.latest_document(other, "doc") is None
    finally:
        await store.close()
