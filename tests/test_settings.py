from pathlib import Path

import pytest

from marma.errors import ConfigurationError
from marma.providers import build_embedding_provider, build_llm_provider
from marma.providers.litellm import LiteLLMEmbeddingProvider, LiteLLMLLMProvider
from marma.providers.openai import OpenAIEmbeddingProvider, OpenAILLMProvider
from marma.settings import MarmaSettings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "MARMA_PROVIDER",
        "MARMA_API_KEY",
        "MARMA_BASE_URL",
        "MARMA_LLM_MODEL",
        "MARMA_DOCUMENT_TOKEN_LIMIT",
        "MARMA_EMBEDDING_MODEL",
        "MARMA_EMBEDDING_DIMENSIONS",
        "MARMA_DB_PATH",
        "OPENAI_API_KEY",
        "MARMA_LLM_API_KEY",
        "MARMA_EMBEDDING_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_defaults_when_no_env() -> None:
    settings = MarmaSettings()
    assert settings.provider == "openai"
    assert settings.api_key is None
    assert settings.base_url is None
    assert settings.llm_model == "gpt-6-luna"
    assert settings.document_token_limit == 1_000_000
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.embedding_dimensions is None
    assert settings.db_path == Path("data/marma.db")


def test_settings_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARMA_API_KEY", "shared-key")
    monkeypatch.setenv("MARMA_LLM_MODEL", "custom-chat")
    monkeypatch.setenv("MARMA_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("MARMA_EMBEDDING_DIMENSIONS", "768")
    settings = MarmaSettings()
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "shared-key"
    assert settings.llm_model == "custom-chat"
    assert settings.base_url == "http://localhost:11434/v1"
    assert settings.embedding_dimensions == 768


def test_blank_values_are_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARMA_API_KEY", "  ")
    monkeypatch.setenv("MARMA_BASE_URL", "")
    settings = MarmaSettings()
    assert settings.api_key is None
    assert settings.base_url is None


def test_document_token_limit_is_configurable_and_positive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MARMA_DOCUMENT_TOKEN_LIMIT", "250000")
    assert MarmaSettings().document_token_limit == 250_000
    monkeypatch.setenv("MARMA_DOCUMENT_TOKEN_LIMIT", "0")
    with pytest.raises(ValueError):
        MarmaSettings()


def test_api_key_is_masked_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARMA_API_KEY", "super-secret")
    assert "super-secret" not in repr(MarmaSettings())


def test_missing_openai_key_names_the_variable() -> None:
    with pytest.raises(ConfigurationError, match="MARMA_API_KEY"):
        build_llm_provider(MarmaSettings())
    with pytest.raises(ConfigurationError, match="MARMA_API_KEY"):
        build_embedding_provider(MarmaSettings())


def test_old_variable_names_do_not_configure_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "old-openai-key")
    monkeypatch.setenv("MARMA_LLM_API_KEY", "old-llm-key")
    monkeypatch.setenv("MARMA_EMBEDDING_API_KEY", "old-embedding-key")
    with pytest.raises(ConfigurationError, match="MARMA_API_KEY"):
        build_llm_provider(MarmaSettings())


def test_openai_keyless_endpoint_uses_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARMA_BASE_URL", "http://localhost:8000/v1")
    llm = build_llm_provider(MarmaSettings())
    embedder = build_embedding_provider(MarmaSettings())
    assert isinstance(llm, OpenAILLMProvider)
    assert isinstance(embedder, OpenAIEmbeddingProvider)
    assert embedder.dimensions == 1536


def test_embedding_dimensions_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARMA_API_KEY", "key")
    provider = build_embedding_provider(MarmaSettings())
    assert isinstance(provider, OpenAIEmbeddingProvider)
    assert provider.dimensions == 1536


def test_embedding_dimensions_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARMA_API_KEY", "key")
    monkeypatch.setenv("MARMA_EMBEDDING_DIMENSIONS", "256")
    provider = build_embedding_provider(MarmaSettings())
    assert provider.dimensions == 256


def test_litellm_provider_is_keyless_and_uses_explicit_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MARMA_PROVIDER", "litellm")
    monkeypatch.setenv("MARMA_LLM_MODEL", "ollama/llama3.1")
    monkeypatch.setenv("MARMA_EMBEDDING_MODEL", "ollama/nomic-embed-text")
    monkeypatch.setenv("MARMA_EMBEDDING_DIMENSIONS", "768")
    settings = MarmaSettings()
    llm = build_llm_provider(settings)
    embedder = build_embedding_provider(settings)
    assert isinstance(llm, LiteLLMLLMProvider)
    assert isinstance(embedder, LiteLLMEmbeddingProvider)
    assert embedder.dimensions == 768


def test_litellm_requires_embedding_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARMA_PROVIDER", "litellm")
    with pytest.raises(ConfigurationError, match="MARMA_EMBEDDING_DIMENSIONS"):
        build_embedding_provider(MarmaSettings())
