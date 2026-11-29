from datetime import UTC, datetime

from marma.formatting import format_recall
from marma.models import Horizon, RecallHit, Scope, WisdomRecord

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
