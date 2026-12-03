from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection

_INITIAL_MEMORY_COLUMNS = {
    "id",
    "tenant_id",
    "user_id",
    "app_id",
    "namespace",
    "trigger_condition",
    "lesson",
    "tags",
    "salience",
    "horizon",
    "status",
    "reinforcement_count",
    "created_at",
    "updated_at",
    "last_reinforced_at",
    "expires_at",
    "superseded_by",
    "embedding",
}


def _is_unversioned_initial_schema(connection: Connection) -> bool:
    inspector = inspect(connection)
    tables = set(inspector.get_table_names())
    if not {"meta", "memories", "memories_fts", "alembic_version"} <= tables:
        return False
    memory_columns = {column["name"] for column in inspector.get_columns("memories")}
    if not _INITIAL_MEMORY_COLUMNS <= memory_columns:
        return False
    if {"abstraction_level", "links"} & memory_columns:
        return False
    has_revision = connection.execute(
        text("SELECT 1 FROM alembic_version LIMIT 1")
    ).first()
    return has_revision is None


def upgrade_schema(connection: Connection) -> None:
    """Apply packaged schema migrations to the SQLite database."""
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).parent))
    config.attributes["connection"] = connection
    if _is_unversioned_initial_schema(connection):
        command.stamp(config, "0001_initial")
    command.upgrade(config, "head")
