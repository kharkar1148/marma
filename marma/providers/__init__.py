from marma.errors import ConfigurationError
from marma.protocols import EmbeddingProvider, LLMProvider
from marma.providers.openai import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    OpenAIEmbeddingProvider,
    OpenAILLMProvider,
)
from marma.settings import MarmaSettings

KEYLESS_PLACEHOLDER = "not-needed"
_LITELLM_INSTALL_HINT = (
    "Install the optional LiteLLM dependency with `pip install 'marma[litellm]'`"
)


def _api_key(settings: MarmaSettings) -> str | None:
    if settings.api_key is None:
        return None
    value = settings.api_key.get_secret_value().strip()
    return value or None


def _openai_key(settings: MarmaSettings) -> str:
    key = _api_key(settings)
    if key is not None:
        return key
    if settings.base_url is not None:
        return KEYLESS_PLACEHOLDER
    raise ConfigurationError(
        "Set MARMA_API_KEY to use the openai provider "
        "(or set MARMA_BASE_URL for a keyless endpoint)"
    )


def _litellm_llm(
    settings: MarmaSettings, key: str | None
) -> LLMProvider:
    try:
        from marma.providers.litellm import LiteLLMLLMProvider
    except ImportError as exc:
        raise ConfigurationError(_LITELLM_INSTALL_HINT) from exc
    return LiteLLMLLMProvider(
        api_key=key,
        model=settings.llm_model,
        base_url=settings.base_url,
    )


def _litellm_embeddings(
    settings: MarmaSettings, key: str | None
) -> EmbeddingProvider:
    try:
        from marma.providers.litellm import LiteLLMEmbeddingProvider
    except ImportError as exc:
        raise ConfigurationError(_LITELLM_INSTALL_HINT) from exc
    dimensions = settings.embedding_dimensions
    if dimensions is None:
        raise ConfigurationError(
            "Set MARMA_EMBEDDING_DIMENSIONS when using the litellm provider "
            "(for example MARMA_EMBEDDING_DIMENSIONS=768 for ollama/nomic-embed-text)"
        )
    return LiteLLMEmbeddingProvider(
        api_key=key,
        model=settings.embedding_model,
        dimensions=dimensions,
        base_url=settings.base_url,
    )


def build_llm_provider(settings: MarmaSettings) -> LLMProvider:
    if settings.provider == "openai":
        return OpenAILLMProvider(
            api_key=_openai_key(settings),
            model=settings.llm_model,
            base_url=settings.base_url,
        )
    if settings.provider == "litellm":
        return _litellm_llm(settings, _api_key(settings))
    raise ConfigurationError(f"Unknown provider: {settings.provider!r}")


def build_embedding_provider(settings: MarmaSettings) -> EmbeddingProvider:
    if settings.provider == "openai":
        return OpenAIEmbeddingProvider(
            api_key=_openai_key(settings),
            model=settings.embedding_model,
            base_url=settings.base_url,
            dimensions=settings.embedding_dimensions,
        )
    if settings.provider == "litellm":
        return _litellm_embeddings(settings, _api_key(settings))
    raise ConfigurationError(f"Unknown provider: {settings.provider!r}")


__all__ = [
    "DEFAULT_EMBEDDING_DIMENSIONS",
    "build_embedding_provider",
    "build_llm_provider",
]
