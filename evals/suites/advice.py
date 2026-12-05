"""Advice synthesis evaluation suite."""

from datetime import datetime
from pathlib import Path

from evals.judge import LLMJudge
from evals.providers import ProviderBundle
from evals.runtime import append_failure, create_runtime
from evals.schema import AdviceCase, CaseResult
from marma.synthesis import Recommendation


async def run_case(
    case: AdviceCase,
    *,
    providers: ProviderBundle,
    tmp_path: Path,
    clock: datetime,
    judge: LLMJudge | None = None,
) -> CaseResult:
    result = CaseResult(suite="advice", case_id=case.id, passed=True)
    runtime = await create_runtime(
        case_id=case.id,
        providers=providers,
        scope=case.scope,
        db_path=tmp_path / f"{case.id}.db",
        clock=clock,
    )
    try:
        await runtime.seed(case.memories)
        recommendation = await runtime.engine.advise(
            runtime.scope, case.situation, limit=case.limit
        )
        if case.expect_none:
            if recommendation is not None:
                append_failure(result, "expected no advice, but recommend() returned a result")
            result.metrics = {"citation_precision": 1.0, "citation_recall": 1.0, "judge_score": 0.0}
            result.details = {"recommendation": None}
            return result

        if recommendation is None:
            append_failure(result, "expected advice, but advise() returned None")
            result.metrics = {"citation_precision": 0.0, "citation_recall": 0.0, "judge_score": 0.0}
            return result

        cited = [
            runtime.id_to_key.get(memory_id, memory_id)
            for memory_id in recommendation.memory_ids
        ]
        expected = case.expected_memory_keys
        matched = set(cited) & set(expected)
        citation_precision = len(matched) / len(cited) if cited else 1.0 if not expected else 0.0
        citation_recall = len(matched) / len(expected) if expected else 1.0

        missing = sorted(set(expected) - set(cited))
        if missing:
            append_failure(result, f"advice did not cite expected memories {missing}")
        forbidden = sorted(set(cited) & set(case.forbidden_memory_keys))
        if forbidden:
            append_failure(result, f"advice cited forbidden memories {forbidden}")

        judge_score = 0.0
        if case.rubric is not None and judge is not None:
            answer = _format_recommendation(recommendation)
            judged = await judge.score(rubric=case.rubric, answer=answer)
            judge_score = float(judged.score)
            if judged.score < 3:
                append_failure(result, f"judge score {judged.score}/5: {judged.reason}")

        result.metrics = {
            "citation_precision": citation_precision,
            "citation_recall": citation_recall,
            "judge_score": judge_score,
        }
        result.details = {
            "cited": cited,
            "recommendation": recommendation.model_dump(mode="json"),
        }
    finally:
        await runtime.close()
    return result


def _format_recommendation(recommendation: Recommendation) -> str:
    steps = "\n".join(f"- {step}" for step in recommendation.steps)
    return f"{recommendation.recommendation}\n\nSteps:\n{steps}"
