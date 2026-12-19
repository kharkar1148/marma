from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class MarmaSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MARMA_", extra="ignore")

    provider: Literal["openai", "litellm"] = "openai"
    api_key: SecretStr | None = None
    base_url: str | None = None

    llm_model: str = "gpt-6-luna"
    document_token_limit: int = Field(default=1_000_000, ge=1)

    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int | None = Field(default=None, gt=0)

    db_path: Path = Path("data/marma.db")

    @field_validator("api_key", mode="before")
    @classmethod
    def _blank_secret_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("base_url", mode="before")
    @classmethod
    def _blank_url_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value
