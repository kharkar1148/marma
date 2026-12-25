import asyncio
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from threading import Event

import pytest
from pydantic import BaseModel

from marma import document_files
from marma._pdf_worker import MAX_PDF_BYTES, MAX_PDF_PAGES, MAX_PDF_TEXT_CHARS
from marma.documents import (
    ChunkDraft,
    CompiledProcedures,
    ProcedureCandidate,
    chunk_text,
    compile_chunk,
    normalize_document_text,
)
from marma.engine import MarmaEngine, _MeteredLLM
from marma.errors import DocumentTokenLimitExceeded, PDFWorkersBusy
from marma.formatting import format_recall
from marma.models import (
    DocumentChunk,
    DocumentKind,
    DocumentProcessingStats,
    DocumentSource,
    EventPayload,
    ExplicitMemory,
    Horizon,
    MemoryEvidence,
    MemoryStatus,
    Scope,
    WisdomCandidate,
    WisdomRecord,
)
from marma.protocols import DocumentStore, LLMProvider, MemoryStore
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
from tests.fakes import FakeEmbedder, FakeLLM, make_pdf

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = Scope(tenant_id="t1", app_id="app-a")
OTHER_SCOPE = Scope(tenant_id="t1", app_id="app-b")


class SequenceLLM:
    def __init__(self, responses: Sequence[BaseModel] = ()) -> None:
        self._responses = list(responses)
        self.calls: list[type[BaseModel]] = []
        self.completion_limits: list[int | None] = []

    def enqueue(self, *responses: BaseModel) -> None:
        self._responses.extend(responses)

    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
        max_completion_tokens: int | None = None,
    ) -> T:
        self.calls.append(response_model)
        self.completion_limits.append(max_completion_tokens)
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
        max_completion_tokens: int | None = None,
    ) -> T:
        response = await super().extract(
            messages=messages, response_model=response_model
        )
        record_llm_usage(prompt_tokens=10, completion_tokens=5)
        return response


async def test_metered_llm_passes_a_per_call_completion_limit() -> None:
    llm = SequenceLLM([compiled()])
    stats = DocumentProcessingStats()
    meter = _MeteredLLM(llm, stats, token_limit=100_000)

    await meter.extract(
        messages=[{"role": "user", "content": "extract procedures"}],
        response_model=CompiledProcedures,
    )

    assert len(llm.completion_limits) == 1
    completion_limit = llm.completion_limits[0]
    assert completion_limit is not None and 1 <= completion_limit <= 8192
    assert 0 < stats.total_tokens <= 100_000


async def test_metered_llm_rejects_a_call_that_cannot_fit_remaining_budget() -> None:
    llm = SequenceLLM([compiled()])
    stats = DocumentProcessingStats()
    meter = _MeteredLLM(llm, stats, token_limit=1)

    with pytest.raises(DocumentTokenLimitExceeded, match="Document token limit"):
        await meter.extract(
            messages=[{"role": "user", "content": "extract procedures"}],
            response_model=CompiledProcedures,
        )

    assert llm.calls == []
    assert stats.llm_calls == 0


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
    llm: LLMProvider,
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


def test_normalize_document_text_ignores_trailing_space_and_crlf() -> None:
    first = normalize_document_text("## Rule\r\nRefunds over $500.   \r\n")
    second = normalize_document_text("## Rule\nRefunds over $500.\n")
    assert first == second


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
    assert "Existing rules from the previous version" not in prompt


# --- document ingestion ----------------------------------------------------


async def test_ingest_pdf_keeps_page_numbers_and_cites_the_source(store: MemoryStore) -> None:
    quote = "# Refunds over $500 require manager approval."
    llm = FakeLLM(
        compiled=compiled(
            procedure(
                trigger="refund over $500",
                lesson="get manager approval",
                quote=quote,
                section="Page 99",
            )
        )
    )
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=FakeEmbedder({"refund over $500": [1.0, 0.0]}),
    )
    try:
        result = await engine.ingest_document(SCOPE, title="Refunds", pdf=make_pdf("", quote))
        chunks = await engine.list_document_chunks(SCOPE, result.document_id)
        assert [(chunk.page, chunk.section, chunk.text) for chunk in chunks] == [
            (2, "Page 2", quote)
        ]
        assert isinstance(store, DocumentStore)
        evidence = await store.list_evidence(result.created)
        assert len(evidence) == 1
        assert evidence[0].section == "Page 2"
        assert evidence[0].page == 2
        assert evidence[0].quote == quote
    finally:
        await engine.close()


async def test_failed_import_rolls_back_memories_evidence_and_supersession(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(store, DocumentStore)
    old_rule = WisdomRecord(
        scope=SCOPE,
        trigger_condition="refund",
        lesson="Ask a manager.",
        salience=0.8,
        horizon=Horizon.LONG_TERM,
        created_at=NOW,
        updated_at=NOW,
    )
    await store.add(old_rule, [1.0, 0.0])
    refund_rule = "Refunds require written approval."
    transfer_rule = "Transfers require approval from two staff members."
    llm = FakeLLM(
        compiled=compiled(
            procedure(trigger="refund", lesson=refund_rule, quote=refund_rule),
            procedure(trigger="transfer", lesson=transfer_rule, quote=transfer_rule),
        ),
        plan=ReconciliationPlan(
            decisions=[
                ReconciliationDecision(
                    candidate_index=0,
                    action=ReconciliationAction.SUPERSEDE,
                    target_id=old_rule.id,
                )
            ]
        ),
    )
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=FakeEmbedder({"refund": [1.0, 0.0], "transfer": [0.0, 1.0]}),
        clock=lambda: NOW,
    )
    attach_evidence = store.attach_evidence
    written: list[str] = []

    async def fail_on_second_evidence(evidence: MemoryEvidence) -> None:
        await attach_evidence(evidence)
        written.append(evidence.memory_id)
        if len(written) == 2:
            raise OSError("simulated evidence write failure")

    monkeypatch.setattr(store, "attach_evidence", fail_on_second_evidence)
    with pytest.raises(OSError, match="simulated evidence write failure"):
        await engine.ingest_document(
            SCOPE, title="Private policy", pdf=make_pdf(f"{refund_rule} {transfer_rule}")
        )

    assert len(written) == 2
    (document,) = await engine.list_documents(SCOPE)
    assert document.status == "failed"
    assert await store.list_evidence(written, active_only=False) == []
    assert await store.get(old_rule.id) == old_rule
    assert await store.scan(SCOPE, list(MemoryStatus)) == [(old_rule, [1.0, 0.0])]
    assert await store.text_search(SCOPE, "transfers", 10) == []
    assert [hit.record.id for hit in await engine.recall(SCOPE, "refund")] == [old_rule.id]

    forgotten = await engine.forget_document(SCOPE, document.document_id)
    assert forgotten.memories_deleted == forgotten.evidence_removed == 0
    assert await engine.list_documents(SCOPE) == []
    assert await store.list_active(SCOPE) == [old_rule]


async def test_forget_document_can_retry_after_a_write_failure(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(store, DocumentStore)
    rule = "Refunds require manager approval."
    engine = MarmaEngine(
        store=store,
        llm=FakeLLM(compiled=compiled(procedure(trigger="refund", lesson=rule, quote=rule))),
        embedder=FakeEmbedder({"refund": [1.0, 0.0]}),
    )
    result = await engine.ingest_document(SCOPE, title="Policy", text=rule)
    delete_document = store.delete_document

    async def fail_after_deleting_source(document_id: str) -> None:
        await delete_document(document_id)
        raise OSError("simulated document deletion failure")

    with monkeypatch.context() as patch:
        patch.setattr(store, "delete_document", fail_after_deleting_source)
        with pytest.raises(OSError, match="simulated document deletion failure"):
            await engine.forget_document(SCOPE, result.document_id)

    assert await engine.get_document(SCOPE, result.document_id) is not None
    assert await engine.list_document_chunks(SCOPE, result.document_id)
    assert len(await store.list_evidence(result.created)) == 1
    assert [hit.record.id for hit in await engine.recall(SCOPE, "refund")] == result.created

    forgotten = await engine.forget_document(SCOPE, result.document_id)
    assert forgotten.memories_deleted == forgotten.evidence_removed == 1
    assert await engine.recall(SCOPE, "refund") == []
    assert await engine.get_document(SCOPE, result.document_id) is None


@pytest.mark.parametrize(
    ("pdf", "error"),
    [
        (b" " * (MAX_PDF_BYTES + 1), "10 MiB"),
        (b"%PDF-1.7\ntruncated", "valid PDF"),
        (make_pdf("rule", encrypted=True), "Encrypted PDFs"),
        (make_pdf(*[""] * (MAX_PDF_PAGES + 1)), "50-page limit"),
        (make_pdf("x" * (MAX_PDF_TEXT_CHARS + 1)), "100,000-character"),
        (make_pdf(""), "no extractable text"),
    ],
    ids=["oversized", "corrupt", "encrypted", "too-many-pages", "too-much-text", "no-text"],
)
async def test_invalid_pdf_is_rejected_before_provider_calls(pdf: bytes, error: str) -> None:
    llm = FakeLLM()
    engine = MarmaEngine(store=InMemoryStore(), llm=llm, embedder=FakeEmbedder({}))
    try:
        with pytest.raises(ValueError, match=error):
            await engine.ingest_document(SCOPE, title="Rejected PDF", pdf=pdf)
        assert llm.calls == []
        assert await engine.list_documents(SCOPE) == []
    finally:
        await engine.close()


async def test_pdf_worker_timeout_does_not_store_source_or_call_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slow_worker = tmp_path / "slow_worker.py"
    slow_worker.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr(document_files, "_PDF_WORKER", slow_worker)
    monkeypatch.setattr(document_files, "PDF_WORKER_TIMEOUT", 0.25)
    llm = FakeLLM()
    engine = MarmaEngine(store=InMemoryStore(), llm=llm, embedder=FakeEmbedder({}))
    try:
        with pytest.raises(ValueError, match="PDF extraction timed out"):
            await engine.schedule_document(SCOPE, title="Policy", pdf=make_pdf("Policy"))
        assert await engine.list_documents(SCOPE) == []
        assert llm.calls == []
    finally:
        await engine.close()


async def test_cancelled_pdf_keeps_worker_slot_until_extraction_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.get_running_loop()
    starting = asyncio.Queue[None]()
    release = Event()

    def blocked_worker(data: bytes) -> list[str]:
        loop.call_soon_threadsafe(starting.put_nowait, None)
        assert release.wait(timeout=5)
        return ["Policy"]

    monkeypatch.setattr(document_files, "_extract_pdf_pages", blocked_worker)
    data = make_pdf("Policy")
    tasks = [
        asyncio.create_task(document_files.chunk_pdf(data))
        for _ in range(document_files.MAX_PDF_WORKERS)
    ]
    try:
        for _ in tasks:
            await asyncio.wait_for(starting.get(), timeout=5)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        with pytest.raises(PDFWorkersBusy):
            await document_files.chunk_pdf(data)
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert tasks[-1].result() == [ChunkDraft(text="Policy", section="Page 1", page=1)]


async def test_pdf_preflight_checks_all_chunks_before_scheduling() -> None:
    llm = FakeLLM(compiled=compiled())
    engine = MarmaEngine(
        store=InMemoryStore(),
        llm=llm,
        embedder=FakeEmbedder({}),
        document_token_limit=15_000,
    )
    try:
        with pytest.raises(DocumentTokenLimitExceeded, match="2 chunks.*15,000"):
            await engine.schedule_document(SCOPE, title="Over budget", pdf=make_pdf("A", "B"))
        assert llm.calls == []
        assert await engine.list_documents(SCOPE) == []

        result = await engine.schedule_document(SCOPE, title="Within budget", pdf=make_pdf("A"))
        assert result.status == "scheduled"
    finally:
        await engine.close()
    assert llm.calls == [CompiledProcedures]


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
    assert document.stats.embedding_tokens > 0
    assert document.stats.total_tokens == 15 + document.stats.embedding_tokens
    assert document.stats.embedding_calls == 1
    assert document.stats.embedded_texts == 1
    assert document.stats.duration_seconds >= 0.0
    records = await engine.list_memories(SCOPE)
    assert len(records) == 1
    llm.enqueue(
        compiled(procedure(
            trigger="customer requests a refund over $500",
            lesson="require manager approval before approving the refund",
            quote="Refunds over $500 require manager approval.",
            rule_key="refund-approval",
            section="Refunds",
        )),
        noop(records[0].id),
    )
    summaries = await engine.list_documents(SCOPE)
    assert summaries[0].status == "ready"
    assert summaries[0].rule_count == 1
    assert summaries[0].stats == document.stats

    again = await engine.schedule_document(
        SCOPE, title="Refund Policy", text=text, document_key="refund-policy"
    )
    assert again.status == "scheduled"
    assert again.document_id != result.document_id
    await engine.wait_for_documents()
    assert len(await engine.list_documents(SCOPE)) == 2
    repeated = await engine.get_document(SCOPE, again.document_id)
    assert repeated is not None and repeated.status == "ready"
    assert repeated.stats is not None and repeated.stats.llm_calls == 2
    await engine.close()


async def test_background_documents_are_limited_to_ten_concurrent_tasks() -> None:
    gate = asyncio.Event()
    all_started = asyncio.Event()
    active = 0
    max_active = 0

    class BlockingEmptyLLM:
        async def extract[T: BaseModel](
            self,
            *,
            messages: Sequence[Mapping[str, str]],
            response_model: type[T],
            max_completion_tokens: int | None = None,
        ) -> T:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            if active == 10:
                all_started.set()
            await gate.wait()
            active -= 1
            return compiled()  # type: ignore[return-value]

    engine = make_engine(llm=BlockingEmptyLLM(), mapping={})
    scheduled = []
    for index in range(12):
        scheduled.append(
            await engine.schedule_document(
                SCOPE,
                title=f"Doc {index}",
                text=f"Rule {index} applies.",
                document_key=f"doc-{index}",
            )
        )

    await asyncio.wait_for(all_started.wait(), timeout=2)
    await asyncio.sleep(0)
    assert max_active == 10
    assert len(engine._document_tasks) == 12

    gate.set()
    await engine.wait_for_documents()
    assert max_active == 10
    for item in scheduled:
        document = await engine.get_document(SCOPE, item.document_id)
        assert document is not None and document.status == "ready"
    await engine.close()


async def test_forget_document_cancels_inflight_processing() -> None:
    started = asyncio.Event()

    class BlockingLLM:
        async def extract[T: BaseModel](
            self,
            *,
            messages: Sequence[Mapping[str, str]],
            response_model: type[T],
            max_completion_tokens: int | None = None,
        ) -> T:
            started.set()
            await asyncio.sleep(60)
            return compiled()  # type: ignore[return-value]

    engine = make_engine(llm=BlockingLLM(), mapping={})
    scheduled = await engine.schedule_document(
        SCOPE, title="Doc", text="Rule A applies.", document_key="doc"
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    assert scheduled.document_id in engine._document_tasks

    forgotten = await engine.forget_document(SCOPE, scheduled.document_id)
    assert forgotten.memories_deleted == 0
    assert forgotten.evidence_removed == 0
    assert await engine.get_document(SCOPE, scheduled.document_id) is None
    assert scheduled.document_id not in engine._document_tasks
    assert await engine._require_documents().list_evidence([]) == []
    assert await engine.list_documents(SCOPE) == []
    assert await engine.list_memories(SCOPE) == []
    await engine.close()


async def test_worker_aborts_if_document_is_deleted_mid_processing() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    llm = SequenceLLM(
        [
            compiled(
                procedure(
                    trigger="trigger a",
                    lesson="do A",
                    quote="Rule A applies.",
                    rule_key="rule-a",
                )
            )
        ]
    )

    class PausingLLM(SequenceLLM):
        async def extract[T: BaseModel](
            self,
            *,
            messages: Sequence[Mapping[str, str]],
            response_model: type[T],
            max_completion_tokens: int | None = None,
        ) -> T:
            started.set()
            await release.wait()
            return await super().extract(
                messages=messages,
                response_model=response_model,
                max_completion_tokens=max_completion_tokens,
            )

    pausing = PausingLLM(llm._responses)
    engine = make_engine(llm=pausing, mapping={"trigger a": 0})
    scheduled = await engine.schedule_document(
        SCOPE, title="Doc", text="Rule A applies.", document_key="doc"
    )
    await asyncio.wait_for(started.wait(), timeout=2)

    documents = engine._require_documents()
    await documents.delete_document(scheduled.document_id)
    release.set()
    await engine.wait_for_documents()

    assert await engine.list_memories(SCOPE) == []
    assert await documents.list_evidence([]) == []
    await engine.close()


async def test_background_document_failure_and_reupload_create_independent_sources() -> None:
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
    assert retry.document_id != scheduled.document_id
    ready = await engine.get_document(SCOPE, retry.document_id)
    assert ready is not None
    assert ready.status == "ready"
    await engine.close()


async def test_resume_pending_document_processes_it_and_marks_interrupted_failed() -> None:
    store = InMemoryStore()
    pending_text = "Rule A applies to trigger a."
    pending = DocumentSource(
        scope=SCOPE,
        document_key="pending-doc",
        title="Pending",
        kind=DocumentKind.SOP,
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
    interrupted = DocumentSource(
        scope=SCOPE,
        document_key="interrupted-doc",
        title="Interrupted",
        kind=DocumentKind.SOP,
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


async def test_identical_upload_is_independent_and_reconciles_to_existing_memory() -> None:
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping={"trigger a": 0})
    text = "## Rules\nRule A applies to trigger a."
    llm.enqueue(
        compiled(
            procedure(trigger="trigger a", lesson="do A", quote="Rule A applies", rule_key="a")
        )
    )
    first = await engine.ingest_document(SCOPE, title="Doc", text=text, document_key="doc")
    first_memory_id = first.created[0]
    llm.enqueue(
        compiled(
            procedure(trigger="trigger a", lesson="do A", quote="Rule A applies", rule_key="a")
        ),
        noop(first_memory_id),
    )
    second = await engine.ingest_document(SCOPE, title="Doc", text=text, document_key="doc")
    assert first.status == "ingested"
    assert second.status == "ingested"
    assert second.document_id != first.document_id
    assert len(await engine.list_documents(SCOPE)) == 2
    memories = await engine.list_memories(SCOPE)
    assert len(memories) == 1
    evidence = await engine._require_documents().list_evidence([memories[0].id])
    assert {item.document_id for item in evidence} == {first.document_id, second.document_id}


async def test_independent_source_reconciles_similar_rules_without_retiring_omissions() -> None:
    mapping = {"trigger a": 0, "trigger b": 1, "trigger c": 2, "ask about a": 0}
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping=mapping)
    llm.enqueue(
        compiled(
            procedure(trigger="trigger a", lesson="do A", quote="Rule A applies."),
            procedure(trigger="trigger b", lesson="do B old", quote="Rule B is old."),
            procedure(trigger="trigger c", lesson="do C", quote="Rule C applies."),
        )
    )
    first = await engine.ingest_document(
        SCOPE, title="Handbook", text="Rule A applies.\n\nRule B is old.\n\nRule C applies.",
        document_key="handbook",
    )
    old_a, old_b, old_c = first.created

    llm.enqueue(
        compiled(
            procedure(trigger="trigger a", lesson="do A", quote="Rule A applies."),
            procedure(trigger="trigger b", lesson="do B new", quote="Rule B is new."),
        ),
        ReconciliationPlan(
            decisions=[
                ReconciliationDecision(
                    candidate_index=0,
                    action=ReconciliationAction.NOOP,
                    target_id=old_a,
                ),
                ReconciliationDecision(
                    candidate_index=1,
                    action=ReconciliationAction.SUPERSEDE,
                    target_id=old_b,
                ),
            ]
        ),
    )
    second = await engine.ingest_document(
        SCOPE, title="Handbook", text="Rule A applies.\n\nRule B is new.",
        document_key="handbook",
    )

    assert second.document_id != first.document_id
    assert second.unchanged == [old_a]
    assert second.superseded == [old_b]
    assert second.stats is not None and second.stats.llm_calls == 2
    old_record = await engine._store.get(old_c)
    assert old_record is not None and old_record.status == MemoryStatus.ACTIVE
    assert len(await engine.list_documents(SCOPE)) == 2
    active_a_evidence = await engine._require_documents().list_evidence([old_a])
    assert {item.document_id for item in active_a_evidence} == {
        first.document_id,
        second.document_id,
    }


async def test_repeated_policy_source_uses_normal_reconciliation_and_citations() -> None:
    trigger = "customer requests a refund"
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping={trigger: 0, "refund request": 0})
    first_quote = "Refunds over $500 require manager approval."
    llm.enqueue(compiled(procedure(
        trigger=trigger,
        lesson="require manager approval for refunds over $500",
        quote=first_quote,
        section="Refunds",
    )))
    first = await engine.ingest_document(
        SCOPE, title="Refund Policy", text=f"## Refunds\n{first_quote}",
        document_key="refund-policy", kind=DocumentKind.POLICY,
    )

    second_quote = "Refunds over $1000 require manager approval."
    llm.enqueue(
        compiled(procedure(
            trigger=trigger,
            lesson="require manager approval for refunds over $1000",
            quote=second_quote,
            section="Refunds",
        )),
        ReconciliationPlan(decisions=[ReconciliationDecision(
            candidate_index=0,
            action=ReconciliationAction.SUPERSEDE,
            target_id=first.created[0],
        )]),
    )
    second = await engine.ingest_document(
        SCOPE, title="Refund Policy", text=f"## Refunds\n{second_quote}",
        document_key="refund-policy", kind=DocumentKind.POLICY,
    )

    assert second.document_id != first.document_id
    assert second.superseded == first.created
    hits = await engine.recall(SCOPE, "refund request")
    assert len(hits) == 1
    assert hits[0].record.id == second.created[0]
    xml = format_recall(hits)
    assert 'document="Refund Policy"' in xml
    assert "$1000" in xml
    assert 'version=' not in xml
    markdown = format_recall(hits, style="markdown")
    assert "Refund Policy §Refunds" in markdown
    assert "(v" not in markdown
    # Both independent source records remain available for provenance.
    assert await engine.read_source(
        SCOPE,
        first.document_id,
        (await engine.list_document_chunks(SCOPE, first.document_id))[0].id,
    ) is not None


async def test_empty_independent_source_does_not_retire_existing_memories() -> None:
    llm = SequenceLLM()
    engine = make_engine(llm=llm, mapping={"trigger a": 0})
    llm.enqueue(compiled(procedure(
        trigger="trigger a", lesson="do A", quote="Rule A applies to trigger a."
    )))
    first = await engine.ingest_document(
        SCOPE, title="Doc", text="## A\nRule A applies to trigger a.", document_key="doc"
    )
    llm.enqueue(compiled())
    second = await engine.ingest_document(
        SCOPE, title="Doc", text="## Archive\nNo procedures here.", document_key="doc"
    )
    assert second.status == "empty"
    record = await engine._store.get(first.created[0])
    assert record is not None and record.status == MemoryStatus.ACTIVE
    evidence = await engine._require_documents().list_evidence([record.id])
    assert [item.document_id for item in evidence] == [first.document_id]
    assert len(await engine.list_documents(SCOPE)) == 2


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
    documents = engine._require_documents()
    assert len(await documents.list_evidence(first.created)) == 1
    assert len(await engine.list_memories(SCOPE)) == 2


async def test_document_reconciliation_adds_evidence_to_manual_memory() -> None:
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

    manual = await engine._store.get(manual_id)
    assert manual is not None
    assert manual.status == MemoryStatus.ACTIVE


async def test_document_reconciliation_adds_evidence_to_legacy_memory() -> None:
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

    # Removing one independent source preserves the memory supported by the other.
    forgotten_b = await engine.forget_document(SCOPE, doc_b.document_id)
    assert forgotten_b.memories_deleted == 0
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
    document = DocumentSource(
        scope=scope,
        document_key="doc",
        title="Doc",
        kind=DocumentKind.SOP,
        ingested_at=NOW,
    )
    chunks = [
        DocumentChunk(document_id=document.id, ordinal=1, text="second", section="B"),
        DocumentChunk(document_id=document.id, ordinal=0, text="first", section="A"),
    ]
    await store.add_document(document, chunks)
    assert await store.get_document(document.id) == document
    assert await store.list_documents(scope) == [document]
    repeated = DocumentSource(
        scope=scope,
        document_key="doc",
        title="Doc repeat",
        kind=DocumentKind.SOP,
        ingested_at=NOW,
    )
    await store.add_document(repeated, [])
    assert {item.id for item in await store.list_documents(scope)} == {document.id, repeated.id}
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
        document = DocumentSource(
            scope=scope,
            document_key="doc",
            title="Doc",
            kind=DocumentKind.SOP,
            ingested_at=NOW,
        )
        await store.add_document(document, [])
        other = OTHER_SCOPE if scope == SCOPE else SCOPE
        assert await store.list_documents(other) == []
    finally:
        await store.close()
