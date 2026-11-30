from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from marma.models import WisdomRecord

RRF_K = 60


@dataclass(frozen=True)
class RankingWeights:
    relevance: float = 0.5
    salience: float = 0.2
    recency: float = 0.2
    reinforcement: float = 0.1


@dataclass(frozen=True)
class RankingConfig:
    half_life_days: float = 30.0
    weights: RankingWeights = RankingWeights()


def reciprocal_rank_fusion(rankings: Iterable[Sequence[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, record_id in enumerate(ranking, start=1):
            scores[record_id] = scores.get(record_id, 0.0) + 1.0 / (k + rank)
    return scores


def recency_factor(record: WisdomRecord, now: datetime, half_life_days: float) -> float:
    anchor = record.last_reinforced_at or record.created_at
    age_days = max((now - anchor).total_seconds() / 86400.0, 0.0)
    return float(0.5 ** (age_days / half_life_days))


def composite_score(
    record: WisdomRecord,
    *,
    relevance: float,
    now: datetime,
    config: RankingConfig,
) -> float:
    weights = config.weights
    reinforcement = record.reinforcement_count / (record.reinforcement_count + 1)
    return (
        weights.relevance * relevance
        + weights.salience * record.salience
        + weights.recency * recency_factor(record, now, config.half_life_days)
        + weights.reinforcement * reinforcement
    )


def score_records(
    records: Mapping[str, WisdomRecord],
    rrf_scores: Mapping[str, float],
    *,
    now: datetime,
    config: RankingConfig,
) -> list[tuple[str, float]]:
    if not rrf_scores:
        return []
    peak = max(rrf_scores.values())
    scored = [
        (
            record_id,
            composite_score(
                records[record_id],
                relevance=rrf_scores[record_id] / peak,
                now=now,
                config=config,
            ),
        )
        for record_id in rrf_scores
        if record_id in records
    ]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored
