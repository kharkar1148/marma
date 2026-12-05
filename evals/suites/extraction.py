"""Extraction evaluation suite."""

from datetime import datetime
from pathlib import Path

from evals.metrics import extraction_scores, match_text
from evals.providers import ProviderBundle
from evals.runtime import append_failure, create_runtime
from evals.schema import CaseResult, ExtractionCase


async def run_case(
    case: ExtractionCase,
    *,
    providers: ProviderBundle,
    tmp_path: Path,
    clock: datetime,
) -> CaseResult:
    result = CaseResult(suite="extraction", case_id=case.id, passed=True)
    runtime = await create_runtime(
        case_id=case.id,
        providers=providers,
        scope=case.scope,
        db_path=tmp_path / f"{case.id}.db",
        clock=clock,
    )
    try:
        await runtime.seed(case.memories)
        ingest = await runtime.remember(case.input)
        records = await runtime.active_records()
        actual = [(record.trigger_condition, record.lesson) for record in records]
        expected = [
            (item.trigger_condition, item.lesson) for item in case.expected
        ]
        metrics, unmatched_expected, unmatched_actual = extraction_scores(expected, actual)

        for index in unmatched_expected:
            expected_trigger, expected_lesson = expected[index]
            append_failure(
                result,
                f"missing expected memory {expected_trigger!r} -> {expected_lesson!r}",
            )
        for index in unmatched_actual:
            actual_trigger, actual_lesson = actual[index]
            append_failure(
                result,
                f"unexpected memory {actual_trigger!r} -> {actual_lesson!r}",
            )
        forbidden_hit = False
        for phrase in case.forbidden:
            hits = [
                (trigger, lesson)
                for trigger, lesson in actual
                if match_text(f"{trigger} {lesson}", phrase)
            ]
            if hits:
                forbidden_hit = True
                append_failure(result, f"forbidden memory appeared: {hits[0]!r}")
        if not case.expected and actual:
            append_failure(result, f"expected no memories, got {len(actual)}")
        if ingest.skipped_reason is not None and case.expected:
            append_failure(result, f"remember skipped: {ingest.skipped_reason}")

        result.metrics = {
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "forbidden_rate": 1.0 if forbidden_hit else 0.0,
        }
        result.details = {
            "actual": [
                {
                    "trigger_condition": trigger,
                    "lesson": lesson,
                    "abstraction_level": record.abstraction_level,
                }
                for record, (trigger, lesson) in zip(records, actual, strict=True)
            ],
            "skipped_reason": ingest.skipped_reason,
        }
    finally:
        await runtime.close()
    return result
