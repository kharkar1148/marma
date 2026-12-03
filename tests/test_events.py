from datetime import UTC, datetime

from marma import EventPayload, event_to_text
from marma.engine import MarmaEngine
from marma.models import Scope, WisdomCandidate
from marma.reconciliation import ExtractionCandidate, ExtractionResult
from marma.salience import SalienceGate
from marma.stores.memory import InMemoryStore
from tests.fakes import FakeEmbedder, FakeLLM

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = Scope(tenant_id="t1", app_id="support-bot")


def calendar_event(**overrides: object) -> EventPayload:
    values: dict[str, object] = {
        "scope": SCOPE,
        "event_type": "calendar",
        "title": "Dentist",
    }
    values.update(overrides)
    return EventPayload.model_validate(values)


def test_text_includes_calendar_fields() -> None:
    event = calendar_event(
        title="Trip to Lisbon",
        description="Client visit, bring the demo laptop",
        location="Lisbon",
        attendees=["Maria", "Ravi"],
    )
    text = event_to_text(event)
    assert text.startswith("calendar: Trip to Lisbon")
    assert "Client visit, bring the demo laptop" in text
    assert "location=Lisbon" in text
    assert "attendees=Maria, Ravi" in text


def test_text_for_telemetry_event_keeps_data_pairs() -> None:
    event = EventPayload(
        scope=SCOPE,
        event_type="deploy_failed",
        data={"env": "staging", "exit_code": 1, "note": None},
    )
    assert event_to_text(event) == "deploy_failed; env=staging; exit_code=1"


def test_short_calendar_title_passes_gate() -> None:
    assert SalienceGate().allows_event(calendar_event())


def test_ignored_event_type_is_rejected() -> None:
    event = EventPayload(scope=SCOPE, event_type="heartbeat", data={"ok": True})
    assert not SalienceGate().allows_event(event)


async def test_calendar_event_creates_memories_and_is_recallable() -> None:
    store = InMemoryStore()
    event = calendar_event(title="Trip to Lisbon", location="Lisbon")
    text = event_to_text(event)
    llm = FakeLLM(
        candidates=ExtractionResult(
            candidates=[
                ExtractionCandidate(
                    specific=WisdomCandidate(
                        trigger_condition="traveling to Lisbon",
                        lesson="book the tram 28 early",
                        salience=0.8,
                    ),
                    generic=None,
                )
            ]
        )
    )
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=FakeEmbedder({"traveling to Lisbon": [1.0, 0.0], text: [1.0, 0.0]}),
        clock=lambda: NOW,
    )

    result = await engine.ingest_event(event)
    assert len(result.added) == 1

    hits = await engine.recall(event.scope, text, limit=5)
    assert [hit.record.id for hit in hits] == result.added
