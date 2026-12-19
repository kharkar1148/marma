from collections.abc import Mapping, Sequence
from typing import Any

import litellm
from pydantic import BaseModel, ValidationError

from marma.errors import MarmaError
from marma.providers.common import ensure_dimensions
from marma.usage import record_embedding_usage, record_llm_usage, usage_sink_active

DEFAULT_NUM_RETRIES = 2


def _request_kwargs(
    *, model: str, api_key: str | None, base_url: str | None
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"model": model}
    if api_key is not None:
        kwargs["api_key"] = api_key
    if base_url is not None:
        kwargs["api_base"] = base_url
    return kwargs


def _strip_code_fence(content: str) -> str:
    stripped = content.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 2 or not lines[-1].strip().startswith("```"):
        return stripped
    return "\n".join(lines[1:-1]).strip()


class LiteLLMLLMProvider:
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        base_url: str | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url

    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
        max_completion_tokens: int | None = None,
    ) -> T:
        kwargs = _request_kwargs(
            model=self._model, api_key=self._api_key, base_url=self._base_url
        )
        kwargs["messages"] = list(messages)
        kwargs["response_format"] = response_model
        # Avoid automatic retries duplicating billed work outside the document budget.
        kwargs["num_retries"] = 0 if max_completion_tokens is not None else DEFAULT_NUM_RETRIES
        if max_completion_tokens is not None:
            kwargs["max_completion_tokens"] = max_completion_tokens
        try:
            response = await litellm.acompletion(**kwargs)
        except Exception as exc:
            raise MarmaError(f"LiteLLM completion failed: {exc}") from exc

        usage = getattr(response, "usage", None)
        if usage is not None:
            record_llm_usage(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                total_tokens=getattr(usage, "total_tokens", 0) or 0,
            )
        return _parse_response(response, response_model)


def _parse_response[T: BaseModel](response: Any, response_model: type[T]) -> T:
    try:
        message = response.choices[0].message
    except (AttributeError, IndexError, TypeError) as exc:
        raise MarmaError("LiteLLM response did not include a message") from exc

    parsed = getattr(message, "parsed", None)
    if isinstance(parsed, response_model):
        return parsed

    content = getattr(message, "content", None)
    if isinstance(content, Mapping):
        try:
            return response_model.model_validate(content)
        except ValidationError as exc:
            raise MarmaError("LiteLLM response did not match the requested schema") from exc
    if isinstance(content, str) and content.strip():
        candidate = _strip_code_fence(content)
        try:
            return response_model.model_validate_json(candidate)
        except ValidationError as exc:
            raise MarmaError("LiteLLM response did not match the requested schema") from exc
    raise MarmaError("LiteLLM response did not match the requested schema")


class LiteLLMEmbeddingProvider:
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        dimensions: int,
        base_url: str | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._dimensions = dimensions
        self._base_url = base_url

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        kwargs = _request_kwargs(
            model=self._model, api_key=self._api_key, base_url=self._base_url
        )
        kwargs["input"] = list(texts)
        # Document input tokens are budgeted per request; do not silently retry them.
        kwargs["num_retries"] = 0 if usage_sink_active() else DEFAULT_NUM_RETRIES
        try:
            response = await litellm.aembedding(**kwargs)
        except Exception as exc:
            raise MarmaError(f"LiteLLM embedding failed: {exc}") from exc

        usage = getattr(response, "usage", None)
        if usage is not None:
            record_embedding_usage(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                total_tokens=getattr(usage, "total_tokens", 0) or 0,
            )
        vectors = [
            list(item["embedding"]) if isinstance(item, Mapping) else list(item.embedding)
            for item in response.data
        ]
        ensure_dimensions(vectors, self._dimensions)
        return vectors
