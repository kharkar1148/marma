"""Add abstraction levels and typed memory links.

Revision ID: 0002_generalized_memories
Revises: 0001_initial
"""

import json
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_generalized_memories"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "memories",
        sa.Column("abstraction_level", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "memories",
        sa.Column("links", sa.Text(), server_default="[]", nullable=False),
    )

    connection = op.get_bind()
    rows = connection.execute(
        sa.text("SELECT id, superseded_by FROM memories WHERE superseded_by IS NOT NULL")
    )
    for row in rows:
        connection.execute(
            sa.text("UPDATE memories SET links = :links WHERE id = :id"),
            {
                "id": row.id,
                "links": json.dumps([{"type": "superseded_by", "memory_id": row.superseded_by}]),
            },
        )
    op.drop_column("memories", "superseded_by")


def downgrade() -> None:
    op.add_column("memories", sa.Column("superseded_by", sa.String(), nullable=True))
    connection = op.get_bind()
    rows = connection.execute(sa.text("SELECT id, links FROM memories"))
    for row in rows:
        links = json.loads(row.links or "[]")
        superseded_by = next(
            (link["memory_id"] for link in links if link.get("type") == "superseded_by"),
            None,
        )
        if superseded_by is not None:
            connection.execute(
                sa.text("UPDATE memories SET superseded_by = :target WHERE id = :id"),
                {"id": row.id, "target": superseded_by},
            )
    op.drop_column("memories", "links")
    op.drop_column("memories", "abstraction_level")
