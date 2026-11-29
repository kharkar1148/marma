from datetime import UTC, datetime, timedelta

from marma.models import Scope, WisdomRecord
from marma.ranking import (
    RankingConfig,
    composite_score,
    recency_factor,
    reciprocal_rank_fusion,
    score_records,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = Scope(tenant_id="t1")


def make_record(
    record_id: str,
    *,
    salience: float = 0.5,
    reinforcement_count: int = 0,
    created_at: datetime = NOW,
) -> WisdomRecord:
    return WisdomRecord(
        id=record_id,
        scope=SCOPE,
        trigger_condition="t",
        lesson="l",
        salience=salience,
        reinforcement_count=reinforcement_count,
        created_at=created_at,
        updated_at=created_at,
    )


def test_rrf_prefers_higher_ranks() -> None:
    scores = reciprocal_rank_fusion([["a", "b"], ["a", "c"]])
    assert scores["a"] > scores["b"]
    assert scores["a"] > scores["c"]


def test_rrf_rewards_agreement_across_lists() -> None:
    scores = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
    assert scores["b"] > scores["c"]


def test_recency_halves_at_half_life() -> None:
    record = make_record("a", created_at=NOW - timedelta(days=30))
    assert recency_factor(record, NOW, half_life_days=30) == 0.5


def test_recency_uses_last_reinforcement() -> None:
    record = make_record("a", created_at=NOW - timedelta(days=300))
    reinforced = record.model_copy(update={"last_reinforced_at": NOW})
    assert recency_factor(reinforced, NOW, half_life_days=30) == 1.0


def test_higher_salience_wins_at_equal_relevance() -> None:
    config = RankingConfig()
    strong = composite_score(make_record("a", salience=0.9), relevance=1.0, now=NOW, config=config)
    weak = composite_score(make_record("b", salience=0.2), relevance=1.0, now=NOW, config=config)
    assert strong > weak


def test_reinforcement_raises_score() -> None:
    config = RankingConfig()
    reinforced = make_record("a", reinforcement_count=5)
    fresh = make_record("b", reinforcement_count=0)
    assert composite_score(reinforced, relevance=1.0, now=NOW, config=config) > composite_score(
        fresh, relevance=1.0, now=NOW, config=config
    )


def test_score_records_orders_by_composite() -> None:
    records = {
        "a": make_record("a", salience=0.2),
        "b": make_record("b", salience=0.9),
    }
    ranked = score_records(records, {"a": 1.0, "b": 1.0}, now=NOW, config=RankingConfig())
    assert [record_id for record_id, _ in ranked] == ["b", "a"]


def test_score_records_empty_input() -> None:
    assert score_records({}, {}, now=NOW, config=RankingConfig()) == []
