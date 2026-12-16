from collections.abc import Sequence

from pydantic import BaseModel, Field

from marma.models import RecallHit
from marma.protocols import LLMProvider

SYNTHESIS_SYSTEM_PROMPT = """You advise on a situation using only the stored lessons provided.
Each lesson has an id, a trigger (the kind of situation it applies to), and a lesson (what to do).
The user's situation may be broad or high-level, while a lesson's trigger may describe a
specific event, decision, or risk that can arise within it. Treat a lesson as applicable when
its trigger is plausibly part of the user's situation or will come up as they act on it; do not
require the trigger wording to match the situation word-for-word. Ignore only
lessons that are genuinely unrelated to the situation.
Write a short recommendation for the situation, then list concrete steps in order.
Put the ids of the lessons you relied on in memory_ids.
Only say that no lesson applies when none of the provided lessons are relevant; in that case
return empty steps and memory_ids."""


class Recommendation(BaseModel):
    recommendation: str
    steps: list[str] = Field(default_factory=list)
    memory_ids: list[str] = Field(default_factory=list)


def _format_lessons(hits: Sequence[RecallHit]) -> str:
    lines = []
    for hit in hits:
        record = hit.record
        lines.append(
            f"[id={record.id}] when {record.trigger_condition} -> {record.lesson} "
            f"(reinforced {record.reinforcement_count} times)"
        )
    return "\n".join(lines)


async def synthesize(
    llm: LLMProvider,
    situation: str,
    hits: Sequence[RecallHit],
) -> Recommendation:
    recommendation = await llm.extract(
        messages=[
            {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Situation: {situation}\n\nLessons:\n{_format_lessons(hits)}",
            },
        ],
        response_model=Recommendation,
    )
    known_ids = {hit.record.id for hit in hits}
    return recommendation.model_copy(
        update={"memory_ids": [i for i in recommendation.memory_ids if i in known_ids]}
    )
