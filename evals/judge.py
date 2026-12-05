"""Optional LLM-as-judge used for fuzzy extraction and advice scoring."""

from pydantic import BaseModel, Field

from marma.protocols import LLMProvider

JUDGE_SYSTEM_PROMPT = """You grade a candidate answer against a rubric.
Return an integer score from 1 to 5 and a one-sentence reason.
5 means fully correct and grounded, 3 means partially correct, 1 means wrong or unsupported.
"""


class JudgeResult(BaseModel):
    score: int = Field(ge=1, le=5)
    reason: str = ""


class LLMJudge:
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    async def score(self, *, rubric: str, answer: str) -> JudgeResult:
        return await self._llm.extract(
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Rubric:\n{rubric}\n\nAnswer:\n{answer}",
                },
            ],
            response_model=JudgeResult,
        )
