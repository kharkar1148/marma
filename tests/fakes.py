from collections.abc import Mapping, Sequence
from typing import Any, cast

from pydantic import BaseModel

from marma.documents import CompiledProcedures
from marma.models import ExplicitMemory
from marma.reconciliation import ExtractionResult, ReconciliationPlan
from marma.synthesis import Recommendation


class FakeLLM:
    def __init__(
        self,
        *,
        candidates: ExtractionResult | None = None,
        plan: ReconciliationPlan | None = None,
        recommendation: Recommendation | None = None,
        explicit: ExplicitMemory | None = None,
        compiled: CompiledProcedures | None = None,
        responses: Mapping[type[BaseModel], BaseModel] | None = None,
    ) -> None:
        self._responses: dict[type[BaseModel], BaseModel] = {}
        if candidates is not None:
            self._responses[ExtractionResult] = candidates
        if explicit is not None:
            self._responses[ExplicitMemory] = explicit
        if plan is not None:
            self._responses[ReconciliationPlan] = plan
        if recommendation is not None:
            self._responses[Recommendation] = recommendation
        if compiled is not None:
            self._responses[CompiledProcedures] = compiled
        if responses is not None:
            self._responses.update(responses)
        self.calls: list[type[BaseModel]] = []
        self.messages: list[Sequence[Mapping[str, str]]] = []

    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
        max_completion_tokens: int | None = None,
    ) -> T:
        self.calls.append(response_model)
        self.messages.append(messages)
        response: Any = self._responses.get(response_model)
        if response is None:
            raise AssertionError(f"no scripted response for {response_model.__name__}")
        return cast(T, response)


class FakeEmbedder:
    dimensions = 3

    def __init__(self, vectors: Mapping[str, Sequence[float]]) -> None:
        self._vectors = {text: list(vector) for text, vector in vectors.items()}

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(self._vectors[text]) for text in texts]
