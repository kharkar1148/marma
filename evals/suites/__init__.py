"""Suite dispatch for the evaluation harness."""

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from evals.judge import LLMJudge
from evals.providers import ProviderBundle
from evals.schema import (
    AdviceCase,
    CaseResult,
    DocumentCase,
    ExtractionCase,
    RecallCase,
    ReconciliationCase,
)
from evals.suites import advice, documents, extraction, recall, reconciliation

SuiteName = Literal["extraction", "reconciliation", "documents", "recall", "advice"]
SUITE_NAMES: tuple[SuiteName, ...] = (
    "extraction",
    "reconciliation",
    "documents",
    "recall",
    "advice",
)

CASE_TYPES: dict[SuiteName, type[Any]] = {
    "extraction": ExtractionCase,
    "reconciliation": ReconciliationCase,
    "documents": DocumentCase,
    "recall": RecallCase,
    "advice": AdviceCase,
}


async def run_case(
    suite: SuiteName,
    case: Any,
    *,
    providers: ProviderBundle,
    tmp_path: Path,
    clock: datetime,
    judge: LLMJudge | None = None,
) -> CaseResult:
    if suite == "recall":
        return await recall.run_case(
            case, providers=providers, tmp_path=tmp_path, clock=clock
        )
    if suite == "reconciliation":
        return await reconciliation.run_case(
            case, providers=providers, tmp_path=tmp_path, clock=clock
        )
    if suite == "documents":
        return await documents.run_case(
            case, providers=providers, tmp_path=tmp_path, clock=clock
        )
    if suite == "extraction":
        return await extraction.run_case(
            case, providers=providers, tmp_path=tmp_path, clock=clock
        )
    return await advice.run_case(
        case, providers=providers, tmp_path=tmp_path, clock=clock, judge=judge
    )
