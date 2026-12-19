from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from pydantic import BaseModel

from marma.errors import ConfigurationError, MarmaError
from marma.providers.litellm import LiteLLMEmbeddingProvider, LiteLLMLLMProvider


class Answer(BaseModel):
    ok: bool


def _response(content: object, *, usage: object | None = None) -> Any:
    message = SimpleNamespace(content=content)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=usage,
    )


async def test_extract_passes_request_options_and_parses_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    async def fake_acompletion(**kwargs: object) -> Any:
        calls.append(kwargs)
        return _response('{"ok": true}')

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    provider = LiteLLMLLMProvider(
        api_key="secret", model="ollama/llama3.1", base_url="http://localhost:11434"
    )

    result = await provider.extract(
        messages=[{"role": "user", "content": "ping"}],
        response_model=Answer,
        max_completion_tokens=64,
    )

    assert result == Answer(ok=True)
    assert calls[0]["model"] == "ollama/llama3.1"
    assert calls[0]["api_key"] == "secret"
    assert calls[0]["api_base"] == "http://localhost:11434"
    assert calls[0]["response_format"] is Answer
    assert calls[0]["num_retries"] == 0
    assert calls[0]["max_completion_tokens"] == 64


async def test_extract_is_keyless_and_parses_fenced_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    async def fake_acompletion(**kwargs: object) -> Any:
        calls.append(kwargs)
        return _response('```json\n{"ok": false}\n```')

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    provider = LiteLLMLLMProvider(api_key=None, model="ollama/llama3.1")

    result = await provider.extract(
        messages=[{"role": "user", "content": "ping"}],
        response_model=Answer,
    )

    assert result == Answer(ok=False)
    assert "api_key" not in calls[0]
    assert "api_base" not in calls[0]
    assert calls[0]["num_retries"] == 2


async def test_extract_wraps_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_acompletion(**kwargs: object) -> Any:
        raise RuntimeError("upstream down")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    provider = LiteLLMLLMProvider(api_key=None, model="ollama/llama3.1")

    with pytest.raises(MarmaError, match="upstream down"):
        await provider.extract(
            messages=[{"role": "user", "content": "ping"}],
            response_model=Answer,
        )


async def test_extract_rejects_invalid_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_acompletion(**kwargs: object) -> Any:
        return _response('{"unexpected": 1}')

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    provider = LiteLLMLLMProvider(api_key=None, model="ollama/llama3.1")

    with pytest.raises(MarmaError, match="did not match"):
        await provider.extract(
            messages=[{"role": "user", "content": "ping"}],
            response_model=Answer,
        )


async def test_embed_returns_vectors_and_checks_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    async def fake_aembedding(**kwargs: object) -> Any:
        calls.append(kwargs)
        return SimpleNamespace(
            data=[{"embedding": [1.0, 2.0]}, SimpleNamespace(embedding=[3.0, 4.0])],
            usage=SimpleNamespace(prompt_tokens=3, total_tokens=3),
        )

    monkeypatch.setattr(litellm, "aembedding", fake_aembedding)
    provider = LiteLLMEmbeddingProvider(
        api_key=None,
        model="ollama/nomic-embed-text",
        dimensions=2,
        base_url="http://localhost:11434",
    )

    vectors = await provider.embed(["a", "b"])

    assert vectors == [[1.0, 2.0], [3.0, 4.0]]
    assert calls[0]["api_base"] == "http://localhost:11434"
    assert calls[0]["num_retries"] == 2
    assert "dimensions" not in calls[0]


async def test_embed_rejects_mismatched_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_aembedding(**kwargs: object) -> Any:
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[1.0, 2.0, 3.0])],
            usage=None,
        )

    monkeypatch.setattr(litellm, "aembedding", fake_aembedding)
    provider = LiteLLMEmbeddingProvider(
        api_key=None,
        model="ollama/nomic-embed-text",
        dimensions=768,
    )

    with pytest.raises(ConfigurationError, match="returned 3 dimensions"):
        await provider.embed(["a"])
