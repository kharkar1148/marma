"""Create the initial Marma SQLite schema.

Revision ID: 0001_initial
Revises:
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "meta",
        sa.Column("key", sa.String(), nullable=False),
        sa.Column("value", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("key"),
    )
    op.create_table(
        "memories",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("app_id", sa.String(), nullable=True),
        sa.Column("namespace", sa.String(), nullable=False),
        sa.Column("trigger_condition", sa.String(), nullable=False),
        sa.Column("lesson", sa.String(), nullable=False),
        sa.Column("tags", sa.Text(), server_default="[]", nullable=False),
        sa.Column("salience", sa.Float(), nullable=False),
        sa.Column("horizon", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("reinforcement_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.String(), nullable=False),
        sa.Column("updated_at", sa.String(), nullable=False),
        sa.Column("last_reinforced_at", sa.String(), nullable=True),
        sa.Column("expires_at", sa.String(), nullable=True),
        sa.Column("superseded_by", sa.String(), nullable=True),
        sa.Column("embedding", sa.LargeBinary(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "idx_memories_scope",
        "memories",
        ["tenant_id", "namespace", "app_id", "user_id", "status"],
    )
    op.execute(
        """
        CREATE VIRTUAL TABLE memories_fts USING fts5(
            id UNINDEXED,
            text,
            tokenize = 'porter unicode61'
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE memories_fts")
    op.drop_index("idx_memories_scope", table_name="memories")
    op.drop_table("memories")
    op.drop_table("meta")
