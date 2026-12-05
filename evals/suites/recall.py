"""Recall evaluation suite."""

from datetime import datetime
from pathlib import Path

from evals.metrics import forbidden_rate, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from evals.providers import ProviderBundle
from evals.runtime import append_failure, create_runtime
from evals.schema import CaseResult, RecallCase


async def run_case(
    case: RecallCase,
    *,
    providers: ProviderBundle,
    tmp_path: Path,
    clock: datetime,
) -> CaseResult:
    result = CaseResult(suite="recall", case_id=case.id, passed=True)
    runtime = await create_runtime(
        case_id=case.id,
        providers=providers,
        scope=case.scope,
        db_path=tmp_path / f"{case.id}.db",
        clock=clock,
    )
    try:
        await runtime.seed(case.memories)
        recalls: list[float] = []
        precisions: list[float] = []
        reciprocal_ranks: list[float] = []
        ndcgs: list[float] = []
        forbidden_rates: list[float] = []
        query_details: list[dict[str, object]] = []

        for query in case.queries:
            hits = await runtime.engine.recall(runtime.scope, query.query, query.limit)
            retrieved = [runtime.id_to_key.get(hit.record.id, hit.record.id) for hit in hits]
            query_recall = recall_at_k(retrieved, query.relevant, query.limit)
            query_precision = precision_at_k(retrieved, query.relevant, query.limit)
            query_rr = reciprocal_rank(retrieved, query.relevant)
            query_ndcg = ndcg_at_k(retrieved, query.relevant, query.limit)
            query_forbidden = forbidden_rate(retrieved, query.forbidden, query.limit)
            recalls.append(query_recall)
            precisions.append(query_precision)
            reciprocal_ranks.append(query_rr)
            ndcgs.append(query_ndcg)
            forbidden_rates.append(query_forbidden)
            query_details.append(
                {
                    "query": query.query,
                    "retrieved": retrieved,
                    "relevant": query.relevant,
                    "forbidden": query.forbidden,
                    "recall": query_recall,
                    "forbidden_rate": query_forbidden,
                }
            )
            if query_recall < 1.0:
                missing = sorted(set(query.relevant) - set(retrieved[: query.limit]))
                append_failure(result, f"query {query.query!r} missed relevant {missing}")
            if query_forbidden > 0.0:
                leaked = sorted(set(retrieved[: query.limit]) & set(query.forbidden))
                append_failure(result, f"query {query.query!r} retrieved forbidden {leaked}")
            if query.top is not None and (not retrieved or retrieved[0] != query.top):
                actual_top = retrieved[0] if retrieved else None
                append_failure(
                    result,
                    f"query {query.query!r} expected top {query.top!r}, got {actual_top!r}",
                )

        result.metrics = {
            "recall_at_5": _mean(recalls),
            "precision_at_5": _mean(precisions),
            "mrr": _mean(reciprocal_ranks),
            "ndcg_at_5": _mean(ndcgs),
            "forbidden_rate": _mean(forbidden_rates),
        }
        result.details = {"queries": query_details}
        if not case.queries:
            append_failure(result, "case has no queries")
    finally:
        await runtime.close()
    return result


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
