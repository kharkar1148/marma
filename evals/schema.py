"""Pydantic models shared by the evaluation harness."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class SeedMemory(BaseModel):
    """A memory inserted directly into the store before a case runs."""

    key: str
    trigger_condition: str
    lesson: str
    scope: dict[str, str | None] | None = None
    tags: list[str] = Field(default_factory=list)
    salience: float = 0.6
    abstraction_level: Literal[0, 1] = 0
    status: Literal["active", "superseded", "expired"] = "active"
    created_at: datetime | None = None
    expires_at: datetime | None = None


def _default_scope() -> dict[str, str | None]:
    return {"tenant_id": "eval"}


class BaseScenario(BaseModel):
    id: str
    description: str | None = None
    tags: list[str] = Field(default_factory=list)
    scope: dict[str, str | None] = Field(default_factory=_default_scope)
    memories: list[SeedMemory] = Field(default_factory=list)


class ExpectedMemory(BaseModel):
    trigger_condition: str
    lesson: str


class ExtractionCase(BaseScenario):
    input: str
    expected: list[ExpectedMemory] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)


class RecallQuery(BaseModel):
    query: str
    limit: int = 5
    relevant: list[str] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)
    top: str | None = None


class RecallCase(BaseScenario):
    queries: list[RecallQuery] = Field(default_factory=list)


class ExpectedIngestResult(BaseModel):
    added: int | None = None
    updated: list[str] = Field(default_factory=list)
    superseded: list[str] = Field(default_factory=list)
    unchanged: list[str] = Field(default_factory=list)


class ReconciliationStep(BaseModel):
    text: str
    expect: ExpectedIngestResult = Field(default_factory=ExpectedIngestResult)
    new_key: str | None = None
    new_generic_key: str | None = None


class FinalAssertion(BaseModel):
    key: str
    status: str | None = None
    reinforcement_count_gte: int | None = None
    lesson_contains: str | None = None
    trigger_contains: str | None = None
    has_supported_by: str | None = None


class ReconciliationCase(BaseScenario):
    steps: list[ReconciliationStep] = Field(default_factory=list)
    final: list[FinalAssertion] = Field(default_factory=list)


class AdviceCase(BaseScenario):
    situation: str
    limit: int = 5
    expected_memory_keys: list[str] = Field(default_factory=list)
    forbidden_memory_keys: list[str] = Field(default_factory=list)
    rubric: str | None = None
    expect_none: bool = False


class DocumentStep(BaseModel):
    title: str
    text: str
    document_key: str
    kind: str = "sop"
    expect_status: Literal["ingested", "unchanged", "empty"]
    expect_version: int
    expect_created: list[str] = Field(default_factory=list)
    expect_unchanged: list[str] = Field(default_factory=list)
    expect_superseded: list[str] = Field(default_factory=list)
    expect_retired: list[str] = Field(default_factory=list)


class DocumentQuery(BaseModel):
    query: str
    limit: int = 5
    expect_lesson_contains: list[str] = Field(default_factory=list)
    forbid_lesson_contains: list[str] = Field(default_factory=list)
    expect_source_version: int | None = None
    expect_source_title: str | None = None
    expect_empty: bool = False


class DocumentCase(BaseScenario):
    steps: list[DocumentStep] = Field(default_factory=list)
    queries: list[DocumentQuery] = Field(default_factory=list)


class CaseResult(BaseModel):
    suite: str
    case_id: str
    passed: bool
    metrics: dict[str, float] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class SuiteResult(BaseModel):
    suite: str
    cases: list[CaseResult] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(case.passed for case in self.cases)

    def metric(self, name: str) -> float:
        values = [case.metrics[name] for case in self.cases if name in case.metrics]
        return sum(values) / len(values) if values else 0.0


class RunResult(BaseModel):
    model: str | None = None
    embedding_model: str | None = None
    mode: str = "replay"
    suites: list[SuiteResult] = Field(default_factory=list)
    thresholds: dict[str, float] = Field(default_factory=dict)
    threshold_failures: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.threshold_failures and all(suite.passed for suite in self.suites)
