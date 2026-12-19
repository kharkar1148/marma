from collections.abc import Mapping, Sequence
from typing import Any, cast

from openai import AsyncOpenAI
from pydantic import BaseModel

from marma.errors import MarmaError
from marma.providers.common import ensure_dimensions
from marma.usage import record_embedding_usage, record_llm_usage, usage_sink_active

DEFAULT_EMBEDDING_DIMENSIONS = 1536


class OpenAILLMProvider:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str | None = None,
    ) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
        max_completion_tokens: int | None = None,
    ) -> T:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": cast(Any, list(messages)),
            "response_format": response_model,
        }
        if max_completion_tokens is not None:
            kwargs["max_completion_tokens"] = max_completion_tokens
        client = self._client
        if max_completion_tokens is not None:
            # Avoid automatic retries duplicating billed work outside the document budget.
            client = client.with_options(max_retries=0)
        completion = await client.chat.completions.parse(**kwargs)
        usage = getattr(completion, "usage", None)
        if usage is not None:
            record_llm_usage(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                total_tokens=getattr(usage, "total_tokens", 0) or 0,
            )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise MarmaError("LLM response did not match the requested schema")
        return cast(T, parsed)


class OpenAIEmbeddingProvider:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str | None = None,
        dimensions: int | None = None,
    ) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._requested_dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._requested_dimensions or DEFAULT_EMBEDDING_DIMENSIONS

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        kwargs: dict[str, Any] = {"model": self._model, "input": list(texts)}
        if self._requested_dimensions is not None:
            kwargs["dimensions"] = self._requested_dimensions
        client = self._client
        if usage_sink_active():
            # Document input tokens are budgeted per request; do not silently retry them.
            client = client.with_options(max_retries=0)
        response = await client.embeddings.create(**kwargs)
        usage = getattr(response, "usage", None)
        if usage is not None:
            record_embedding_usage(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                total_tokens=getattr(usage, "total_tokens", 0) or 0,
            )
        vectors = [list(item.embedding) for item in response.data]
        ensure_dimensions(vectors, self.dimensions)
        return vectors
