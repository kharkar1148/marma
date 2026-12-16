"""Add background processing status to document versions.

Revision ID: 0004_document_processing
Revises: 0003_documents
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_document_processing"
down_revision: str | None = "0003_documents"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("status", sa.String(), nullable=False, server_default="ready"),
    )
    op.add_column("documents", sa.Column("error", sa.Text(), nullable=True))
    op.create_index("idx_documents_status", "documents", ["status"])


def downgrade() -> None:
    op.drop_index("idx_documents_status", table_name="documents")
    op.drop_column("documents", "error")
    op.drop_column("documents", "status")
