from marma.errors import ConfigurationError
from marma.providers.openai import OpenAIEmbeddingProvider, OpenAILLMProvider
from marma.settings import MarmaSettings


def build_llm_provider(settings: MarmaSettings) -> OpenAILLMProvider:
    if settings.llm_api_key is None:
        raise ConfigurationError(
            "Set MARMA_LLM_API_KEY (or OPENAI_API_KEY) to use the LLM provider"
        )
    return OpenAILLMProvider(
        api_key=settings.llm_api_key.get_secret_value(),
        model=settings.llm_model,
        base_url=settings.llm_base_url,
    )


def build_embedding_provider(settings: MarmaSettings) -> OpenAIEmbeddingProvider:
    if settings.embedding_api_key is None:
        raise ConfigurationError(
            "Set MARMA_EMBEDDING_API_KEY (or OPENAI_API_KEY) to use the embedding provider"
        )
    return OpenAIEmbeddingProvider(
        api_key=settings.embedding_api_key.get_secret_value(),
        model=settings.embedding_model,
        base_url=settings.embedding_base_url,
        dimensions=settings.embedding_dimensions,
    )
