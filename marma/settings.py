from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class MarmaSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MARMA_", extra="ignore")

    llm_provider: Literal["openai"] = "openai"
    llm_model: str = "gpt-6-luna"
    llm_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("MARMA_LLM_API_KEY", "OPENAI_API_KEY"),
    )
    llm_base_url: str | None = None
    document_token_limit: int = Field(default=1_000_000, ge=1)

    embedding_provider: Literal["openai"] = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("MARMA_EMBEDDING_API_KEY", "OPENAI_API_KEY"),
    )
    embedding_base_url: str | None = None
    embedding_dimensions: int | None = Field(default=None, gt=0)

    db_path: Path = Path("data/marma.db")
