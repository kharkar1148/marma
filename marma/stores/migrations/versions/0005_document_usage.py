"""Persist per-version processing statistics on documents.

Revision ID: 0005_document_usage
Revises: 0004_document_processing
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005_document_usage"
down_revision: str | None = "0004_document_processing"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("processing_stats", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("documents", "processing_stats")
