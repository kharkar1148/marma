from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from marma.models import Scope


class MarmaMCPSettings(BaseSettings):
    """Defaults for the scope an MCP server instance reads and writes.

    One server process serves one scope. Run a separate server entry per agent or
    user, passing different ``MARMA_MCP_*`` environment variables in the host config.
    """

    model_config = SettingsConfigDict(env_prefix="MARMA_MCP_", extra="ignore")

    tenant_id: str = "default"
    user_id: str | None = None
    app_id: str | None = None
    namespace: str = Field(default="default", min_length=1)

    def scope(self) -> Scope:
        return Scope(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            app_id=self.app_id,
            namespace=self.namespace,
        )
