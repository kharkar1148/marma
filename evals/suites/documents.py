"""Document-backed procedural memory evaluation suite."""

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from evals.providers import ProviderBundle
from evals.runtime import EvalRuntime, append_failure, create_runtime
from evals.schema import CaseResult, DocumentCase
from marma.models import DocumentKind


async def run_case(
    case: DocumentCase,
    *,
    providers: ProviderBundle,
    tmp_path: Path,
    clock: datetime,
) -> CaseResult:
    result = CaseResult(suite="documents", case_id=case.id, passed=True)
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
            failures_before = len(result.failures)
            ingested = await runtime.engine.ingest_document(
                runtime.scope,
                title=step.title,
                text=step.text,
                document_key=step.document_key,
                kind=DocumentKind(step.kind),
            )
            if ingested.status != step.expect_status:
                append_failure(
                    result,
                    f"step {index}: status {ingested.status!r} != {step.expect_status!r}",
                )
            if ingested.version != step.expect_version:
                append_failure(
                    result,
                    f"step {index}: version {ingested.version} != {step.expect_version}",
                )
            created = await _rule_keys(runtime, ingested.created)
            unchanged = await _rule_keys(runtime, ingested.unchanged)
            superseded = await _rule_keys(runtime, ingested.superseded)
            retired = await _rule_keys(runtime, ingested.retired)
            for label, expected, actual in (
                ("created", step.expect_created, created),
                ("unchanged", step.expect_unchanged, unchanged),
                ("superseded", step.expect_superseded, superseded),
                ("retired", step.expect_retired, retired),
            ):
                if sorted(expected) != actual:
                    append_failure(
                        result,
                        f"step {index}: expected {label} {sorted(expected)}, got {actual}",
                    )
            if len(result.failures) == failures_before:
                passed_steps += 1
            step_details.append(
                {
                    "document_key": step.document_key,
                    "status": ingested.status,
                    "version": ingested.version,
                    "created": created,
                    "unchanged": unchanged,
                    "superseded": superseded,
                    "retired": retired,
                }
            )

        passed_queries = 0
        citation_checks = 0
        citation_passed = 0
        query_details: list[dict[str, object]] = []
        for index, query in enumerate(case.queries):
            failures_before = len(result.failures)
            hits = await runtime.engine.recall(runtime.scope, query.query, query.limit)
            lessons = [hit.record.lesson for hit in hits]
            if query.expect_empty and hits:
                append_failure(
                    result,
                    f"query {index}: expected no hits, got {len(hits)}",
                )
            if query.expect_lesson_contains and not any(
                all(
                    fragment.casefold() in lesson.casefold()
                    for fragment in query.expect_lesson_contains
                )
                for lesson in lessons
            ):
                append_failure(
                    result,
                    f"query {index}: no hit lesson contains "
                    f"{query.expect_lesson_contains!r}",
                )
            for forbidden in query.forbid_lesson_contains:
                if any(forbidden.casefold() in lesson.casefold() for lesson in lessons):
                    append_failure(
                        result,
                        f"query {index}: forbidden lesson fragment {forbidden!r} recalled",
                    )
            if (
                query.expect_source_version is not None
                or query.expect_source_title is not None
            ):
                citation_checks += 1
                cited = any(
                    any(
                        evidence.origin_kind == "document"
                        and evidence.active
                        and (
                            query.expect_source_version is None
                            or evidence.document_version == query.expect_source_version
                        )
                        and (
                            query.expect_source_title is None
                            or evidence.document_title == query.expect_source_title
                        )
                        for evidence in hit.evidence
                    )
                    for hit in hits
                )
                if cited:
                    citation_passed += 1
                else:
                    append_failure(
                        result,
                        f"query {index}: missing citation with version "
                        f"{query.expect_source_version!r} title "
                        f"{query.expect_source_title!r}",
                    )
            if len(result.failures) == failures_before:
                passed_queries += 1
            query_details.append(
                {
                    "query": query.query,
                    "lessons": lessons,
                    "hit_ids": [hit.record.id for hit in hits],
                }
            )

        result.metrics = {
            "step_accuracy": passed_steps / len(case.steps) if case.steps else 0.0,
            "query_accuracy": passed_queries / len(case.queries) if case.queries else 1.0,
            "citation_accuracy": (
                citation_passed / citation_checks if citation_checks else 1.0
            ),
        }
        result.details = {"steps": step_details, "queries": query_details}
        if not case.steps:
            append_failure(result, "case has no steps")
    finally:
        await runtime.close()
    return result


async def _rule_keys(runtime: EvalRuntime, record_ids: Sequence[str]) -> list[str]:
    keys: list[str] = []
    for record_id in record_ids:
        record = await runtime.store.get(record_id)
        key = record.rule_key if record is not None and record.rule_key else record_id
        keys.append(key)
    return sorted(keys)
