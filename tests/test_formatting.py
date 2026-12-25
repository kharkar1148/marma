from datetime import UTC, datetime

from marma.formatting import format_recall
from marma.models import Horizon, MemoryEvidence, RecallHit, Scope, WisdomRecord

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def hit(trigger: str, lesson: str, record_id: str = "abc123") -> RecallHit:
    record = WisdomRecord(
        id=record_id,
        scope=Scope(tenant_id="t1"),
        trigger_condition=trigger,
        lesson=lesson,
        salience=0.8,
        horizon=Horizon.LONG_TERM,
        created_at=NOW,
        updated_at=NOW,
    )
    return RecallHit(record=record, score=0.5)


def test_empty_hits_render_nothing() -> None:
    assert format_recall([]) == ""
    assert format_recall([], style="markdown") == ""


def test_xml_includes_metadata_and_content() -> None:
    output = format_recall([hit("deploy fails", "run migrations")])
    assert output.startswith("<memories>")
    assert output.endswith("</memories>")
    assert 'id="abc123"' in output
    assert 'salience="0.80"' in output
    assert 'horizon="long_term"' in output
    assert "<trigger>deploy fails</trigger>" in output
    assert "<lesson>run migrations</lesson>" in output


def test_xml_escapes_user_content() -> None:
    output = format_recall([hit("a <b> & c", "use </lesson> carefully")])
    assert "a &lt;b&gt; &amp; c" in output
    assert "use &lt;/lesson&gt; carefully" in output


def test_markdown_lists_each_lesson() -> None:
    output = format_recall(
        [hit("deploy fails", "run migrations"), hit("rollback", "snapshot", "def456")],
        style="markdown",
    )
    assert output.splitlines()[0] == "## Relevant lessons"
    assert "- When deploy fails: run migrations" in output
    assert "- When rollback: snapshot" in output


def test_markdown_renders_a_single_when_prefix() -> None:
    output = format_recall(
        [
            hit("  when deploy fails", "run migrations"),
            hit("When WHEN\trollback starts", "snapshot"),
            hit("When2Meet registration opens", "share the link"),
        ],
        style="markdown",
    )
    assert output.splitlines()[1:] == [
        "- When deploy fails: run migrations",
        "- When rollback starts: snapshot",
        "- When When2Meet registration opens: share the link",
    ]


def document_hit(*, active: bool = True) -> RecallHit:
    base = hit("customer asks for a refund over $500", "require manager approval")
    evidence = MemoryEvidence(
        memory_id=base.record.id,
        origin_kind="document",
        source_id="doc-1",
        document_id="doc-1",
        chunk_id="chunk-1",
        quote="Refunds over $500 require manager approval.",
        section="Refunds",
        document_title="Refund Policy",
        active=active,
        created_at=NOW,
    )
    return base.model_copy(update={"evidence": [evidence]})


def test_xml_includes_document_citations() -> None:
    output = format_recall([document_hit()])
    assert (
        '<source document="Refund Policy" section="Refunds" '
        'document_id="doc-1" chunk_id="chunk-1">'
        "Refunds over $500 require manager approval.</source>"
    ) in output


def test_markdown_includes_document_citations() -> None:
    output = format_recall([document_hit()], style="markdown")
    assert (
        "- When customer asks for a refund over $500: require manager approval"
        " — *Refund Policy §Refunds*"
    ) in output


def test_inactive_evidence_is_not_cited() -> None:
    output = format_recall([document_hit(active=False)])
    assert "<source" not in output
    plain = hit("customer asks for a refund over $500", "require manager approval")
    assert output == format_recall([plain])


def test_output_without_evidence_is_unchanged() -> None:
    plain = hit("deploy fails", "run migrations")
    assert format_recall([plain]) == (
        "<memories>\n"
        '  <memory id="abc123" salience="0.80" horizon="long_term">\n'
        "    <trigger>deploy fails</trigger>\n"
        "    <lesson>run migrations</lesson>\n"
        "  </memory>\n"
        "</memories>"
    )
    assert format_recall([plain], style="markdown") == (
        "## Relevant lessons\n"
        "- When deploy fails: run migrations"
    )
