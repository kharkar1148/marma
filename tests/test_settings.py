from pathlib import Path

import pytest

from marma.errors import ConfigurationError
from marma.providers import build_embedding_provider, build_llm_provider
from marma.settings import MarmaSettings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "MARMA_LLM_API_KEY",
        "MARMA_EMBEDDING_API_KEY",
        "MARMA_LLM_MODEL",
        "MARMA_DOCUMENT_TOKEN_LIMIT",
        "MARMA_EMBEDDING_MODEL",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_defaults_when_no_env() -> None:
    settings = MarmaSettings()
    assert settings.llm_provider == "openai"
    assert settings.llm_model == "gpt-6-luna"
    assert settings.document_token_limit == 1_000_000
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.llm_api_key is None
    assert settings.db_path == Path("data/marma.db")


def test_marma_keys_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARMA_LLM_API_KEY", "llm-key")
    monkeypatch.setenv("MARMA_EMBEDDING_API_KEY", "emb-key")
    monkeypatch.setenv("MARMA_LLM_MODEL", "custom-chat")
    settings = MarmaSettings()
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "llm-key"
    assert settings.embedding_api_key is not None
    assert settings.embedding_api_key.get_secret_value() == "emb-key"
    assert settings.llm_model == "custom-chat"


def test_document_token_limit_is_configurable_and_positive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MARMA_DOCUMENT_TOKEN_LIMIT", "250000")
    assert MarmaSettings().document_token_limit == 250_000
    monkeypatch.setenv("MARMA_DOCUMENT_TOKEN_LIMIT", "0")
    with pytest.raises(ValueError):
        MarmaSettings()


def test_openai_key_is_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "shared-key")
    settings = MarmaSettings()
    assert settings.llm_api_key is not None
    assert settings.embedding_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "shared-key"
    assert settings.embedding_api_key.get_secret_value() == "shared-key"


def test_marma_key_overrides_openai_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "shared-key")
    monkeypatch.setenv("MARMA_LLM_API_KEY", "llm-only")
    settings = MarmaSettings()
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "llm-only"


def test_api_keys_are_masked_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARMA_LLM_API_KEY", "super-secret")
    assert "super-secret" not in repr(MarmaSettings())


def test_missing_llm_key_names_the_variable() -> None:
    with pytest.raises(ConfigurationError, match="MARMA_LLM_API_KEY"):
        build_llm_provider(MarmaSettings())


def test_missing_embedding_key_names_the_variable() -> None:
    with pytest.raises(ConfigurationError, match="MARMA_EMBEDDING_API_KEY"):
        build_embedding_provider(MarmaSettings())


def test_embedding_dimensions_default_when_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MARMA_EMBEDDING_API_KEY", "emb-key")
    provider = build_embedding_provider(MarmaSettings())
    assert provider.dimensions == 1536


def test_embedding_dimensions_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARMA_EMBEDDING_API_KEY", "emb-key")
    monkeypatch.setenv("MARMA_EMBEDDING_DIMENSIONS", "256")
    provider = build_embedding_provider(MarmaSettings())
    assert provider.dimensions == 256
