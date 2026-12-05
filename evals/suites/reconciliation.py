"""Reconciliation evaluation suite."""

from datetime import datetime
from pathlib import Path

from evals.providers import ProviderBundle
from evals.runtime import EvalRuntime, append_failure, create_runtime
from evals.schema import CaseResult, ReconciliationCase
from marma.models import MemoryLinkType


async def run_case(
    case: ReconciliationCase,
    *,
    providers: ProviderBundle,
    tmp_path: Path,
    clock: datetime,
) -> CaseResult:
    result = CaseResult(suite="reconciliation", case_id=case.id, passed=True)
    runtime = await create_runtime(
        case_id=case.id,
        providers=providers,
        scope=case.scope,
        db_path=tmp_path / f"{case.id}.db",
        clock=clock,
    )
    try:
        await runtime.seed(case.memories)
        passed_steps = 0
        step_details: list[dict[str, object]] = []

        for index, step in enumerate(case.steps):
            failures_before_step = set(result.failures)
            ingest = await runtime.remember(step.text)
            if step.new_key is not None and ingest.added:
                runtime.register_new(step.new_key, ingest.added[0])
            if step.new_generic_key is not None and len(ingest.added) > 1:
                runtime.register_new(step.new_generic_key, ingest.added[1])

            expected = step.expect
            if expected.added is not None and len(ingest.added) != expected.added:
                append_failure(
                    result,
                    f"step {index}: expected {expected.added} added, got {len(ingest.added)}",
                )
            _compare_keys(result, index, "updated", expected.updated, ingest.updated, runtime)
            _compare_keys(
                result, index, "superseded", expected.superseded, ingest.superseded, runtime
            )
            _compare_keys(
                result, index, "unchanged", expected.unchanged, ingest.unchanged, runtime
            )
            if step.new_key is not None and not ingest.added:
                append_failure(result, f"step {index}: expected a new record for {step.new_key!r}")
            if len(result.failures) == len(failures_before_step):
                passed_steps += 1
            step_details.append(
                {
                    "text": step.text,
                    "added": ingest.added,
                    "updated": runtime.keys_for(ingest.updated),
                    "superseded": runtime.keys_for(ingest.superseded),
                    "unchanged": runtime.keys_for(ingest.unchanged),
                    "skipped_reason": ingest.skipped_reason,
                }
            )

        passed_final = 0
        for assertion in case.final:
            failures_before_final = len(result.failures)
            record = await runtime.record_for_key(assertion.key)
            if record is None:
                append_failure(result, f"final: missing record {assertion.key!r}")
                continue
            if assertion.status is not None and record.status.value != assertion.status:
                append_failure(
                    result,
                    f"final {assertion.key!r}: status {record.status.value!r} != "
                    f"{assertion.status!r}",
                )
            if (
                assertion.reinforcement_count_gte is not None
                and record.reinforcement_count < assertion.reinforcement_count_gte
            ):
                append_failure(
                    result,
                    f"final {assertion.key!r}: reinforcement_count "
                    f"{record.reinforcement_count} < {assertion.reinforcement_count_gte}",
                )
            if (
                assertion.lesson_contains is not None
                and assertion.lesson_contains.casefold() not in record.lesson.casefold()
            ):
                append_failure(
                    result,
                    f"final {assertion.key!r}: lesson does not contain "
                    f"{assertion.lesson_contains!r}",
                )
            if (
                assertion.trigger_contains is not None
                and assertion.trigger_contains.casefold() not in record.trigger_condition.casefold()
            ):
                append_failure(
                    result,
                    f"final {assertion.key!r}: trigger does not contain "
                    f"{assertion.trigger_contains!r}",
                )
            if assertion.has_supported_by is not None:
                target_id = runtime.key_to_id.get(
                    assertion.has_supported_by, assertion.has_supported_by
                )
                supported = any(
                    link.type == MemoryLinkType.SUPPORTED_BY and link.memory_id == target_id
                    for link in record.links
                )
                if not supported:
                    append_failure(
                        result,
                        f"final {assertion.key!r}: missing supported_by "
                        f"{assertion.has_supported_by!r}",
                    )
            if len(result.failures) == failures_before_final:
                passed_final += 1

        result.metrics = {
            "action_accuracy": passed_steps / len(case.steps) if case.steps else 0.0,
            "final_accuracy": passed_final / len(case.final) if case.final else 1.0,
        }
        result.details = {"steps": step_details}
    finally:
        await runtime.close()
    return result


def _compare_keys(
    result: CaseResult,
    step_index: int,
    field: str,
    expected: list[str],
    actual_ids: list[str],
    runtime: EvalRuntime,
) -> None:
    actual = sorted(runtime.keys_for(actual_ids))
    if sorted(expected) != actual:
        append_failure(
            result,
            f"step {step_index}: expected {field} {sorted(expected)}, got {actual}",
        )
