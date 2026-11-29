from datetime import UTC, datetime

from marma.engine import MarmaEngine
from marma.models import Scope, WisdomRecord
from marma.stores.memory import InMemoryStore
from marma.synthesis import Recommendation
from tests.fakes import FakeEmbedder, FakeLLM

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = Scope(tenant_id="t1", app_id="app-a")
SITUATION = "booking a flight to Lisbon"


async def seed(
    store: InMemoryStore, trigger: str, lesson: str, vector: list[float]
) -> WisdomRecord:
    record = WisdomRecord(
        scope=SCOPE,
        trigger_condition=trigger,
        lesson=lesson,
        salience=0.6,
        created_at=NOW,
        updated_at=NOW,
    )
    await store.add(record, vector)
    return record


async def test_advise_without_memories_returns_none_and_skips_synthesis() -> None:
    llm = FakeLLM(recommendation=Recommendation(recommendation="unused"))
    engine = MarmaEngine(
        store=InMemoryStore(),
        llm=llm,
        embedder=FakeEmbedder({SITUATION: [1.0, 0.0]}),
        clock=lambda: NOW,
    )
    assert await engine.advise(SCOPE, SITUATION) is None
    assert llm.calls == []


async def test_advise_returns_recommendation_and_filters_unknown_ids() -> None:
    store = InMemoryStore()
    await seed(store, "visiting Lisbon", "take the 28 tram early", [1.0, 0.0])
    flight = await seed(store, "booking flights", "book economy 14 days ahead", [0.9, 0.1])

    llm = FakeLLM(
        recommendation=Recommendation(
            recommendation="Book economy at least two weeks out.",
            steps=["Pick an economy fare", "Book 14+ days ahead"],
            memory_ids=[flight.id, "made-up-id"],
        )
    )
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=FakeEmbedder({SITUATION: [1.0, 0.0]}),
        clock=lambda: NOW,
    )

    advice = await engine.advise(SCOPE, SITUATION)

    assert advice is not None
    assert advice.recommendation == "Book economy at least two weeks out."
    assert advice.steps == ["Pick an economy fare", "Book 14+ days ahead"]
    assert advice.memory_ids == [flight.id]


async def test_synthesis_prompt_contains_situation_and_lesson_ids() -> None:
    store = InMemoryStore()
    record = await seed(store, "visiting Lisbon", "take the 28 tram early", [1.0, 0.0])
    llm = FakeLLM(recommendation=Recommendation(recommendation="ok"))
    engine = MarmaEngine(
        store=store,
        llm=llm,
        embedder=FakeEmbedder({SITUATION: [1.0, 0.0]}),
        clock=lambda: NOW,
    )

    await engine.advise(SCOPE, SITUATION)

    user_message = llm.messages[0][1]["content"]
    assert f"Situation: {SITUATION}" in user_message
    assert f"[id={record.id}]" in user_message
    assert "take the 28 tram early" in user_message
