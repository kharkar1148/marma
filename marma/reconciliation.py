from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import BaseModel, Field

from marma.models import WisdomCandidate, WisdomRecord
from marma.protocols import LLMProvider

EXTRACTION_SYSTEM_PROMPT = """You distill reusable procedural wisdom from events and conversations.
Each lesson is a rule. `trigger_condition` describes a recognizable situation.
`lesson` says what to do or avoid in that situation.
Extract only lessons that would help in a future, similar situation.
Skip routine events, one-off facts, and small talk.
Set `salience` from 0 to 1 by how useful and important the lesson is.
Set `ttl_seconds` only when the lesson is clearly temporary. Otherwise leave it null.
Return an empty list if nothing is worth remembering."""

RECONCILIATION_SYSTEM_PROMPT = """You reconcile new candidate lessons with existing memories.
For each candidate, choose exactly one action:
- ADD: no existing memory covers this situation. Leave target_id null.
- UPDATE: an existing memory covers the same situation. Refine it with the
  candidate's wording. Set target_id to that memory.
- SUPERSEDE: the candidate contradicts or replaces an existing memory.
  Set target_id to the memory it replaces.
- NOOP: an existing memory already captures the candidate. Set target_id to
  that memory.
Only use a target_id listed under that candidate.
Refer to candidates by their candidate_index. Give a short reason."""


class ExtractionResult(BaseModel):
    candidates: list[WisdomCandidate] = Field(default_factory=list)


class ReconciliationAction(StrEnum):
    ADD = "ADD"
    UPDATE = "UPDATE"
    SUPERSEDE = "SUPERSEDE"
    NOOP = "NOOP"


class ReconciliationDecision(BaseModel):
    candidate_index: int
    action: ReconciliationAction
    target_id: str | None = None
    reason: str = ""


class ReconciliationPlan(BaseModel):
    decisions: list[ReconciliationDecision] = Field(default_factory=list)


@dataclass(frozen=True)
class ReconciliationConfig:
    top_k: int = 5
    min_similarity: float = 0.4


@dataclass(frozen=True)
class PendingCandidate:
    index: int
    candidate: WisdomCandidate
    embedding: list[float]
    neighbors: list[tuple[WisdomRecord, float]] = field(default_factory=list)


async def extract_candidates(llm: LLMProvider, text: str) -> list[WisdomCandidate]:
    result = await llm.extract(
        messages=[
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": f"Source:\n{text}"},
        ],
        response_model=ExtractionResult,
    )
    return result.candidates


def _format_pending(pending: Sequence[PendingCandidate]) -> str:
    blocks: list[str] = []
    for item in pending:
        lines = [
            f"Candidate [candidate_index={item.index}]",
            f"  trigger_condition: {item.candidate.trigger_condition}",
            f"  lesson: {item.candidate.lesson}",
            "  existing matches:",
        ]
        for record, similarity in item.neighbors:
            lines.append(
                f"    - target_id={record.id} similarity={similarity:.2f} "
                f"trigger_condition: {record.trigger_condition} | lesson: {record.lesson} "
                f"| reinforced={record.reinforcement_count}"
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


async def decide_actions(
    llm: LLMProvider, pending: Sequence[PendingCandidate]
) -> dict[int, ReconciliationDecision]:
    plan = await llm.extract(
        messages=[
            {"role": "system", "content": RECONCILIATION_SYSTEM_PROMPT},
            {"role": "user", "content": _format_pending(pending)},
        ],
        response_model=ReconciliationPlan,
    )
    decisions: dict[int, ReconciliationDecision] = {}
    for decision in plan.decisions:
        decisions.setdefault(decision.candidate_index, decision)
    return decisions


def validate_decision(
    decision: ReconciliationDecision | None, pending: PendingCandidate
) -> ReconciliationDecision:
    """Fall back to ADD when the decision is missing or points at an unknown target."""
    add = ReconciliationDecision(
        candidate_index=pending.index,
        action=ReconciliationAction.ADD,
        reason="no valid existing match",
    )
    if decision is None or decision.action == ReconciliationAction.ADD:
        return add if decision is None else decision
    known_ids = {record.id for record, _ in pending.neighbors}
    if decision.target_id not in known_ids:
        return add
    return decision
