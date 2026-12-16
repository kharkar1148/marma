"""Drop version-tracking fields; document rows now represent independent sources.

Revision ID: 0007_remove_document_version_metadata
Revises: 0006_independent_document_sources
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007_remove_document_version_metadata"
down_revision: str | None = "0006_independent_document_sources"
branch_labels: str | Sequence[str] | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.drop_index("idx_documents_scope_key", table_name="documents")
    with op.batch_alter_table("documents", recreate="always") as batch_op:
        batch_op.drop_column("version")
        batch_op.drop_column("content_hash")
    op.create_index(
        "idx_documents_scope_key",
        "documents",
        ["tenant_id", "namespace", "app_id", "user_id", "document_key"],
    )
    with op.batch_alter_table("memory_evidence", recreate="always") as batch_op:
        batch_op.drop_column("document_version")


def downgrade() -> None:
    op.drop_index("idx_documents_scope_key", table_name="documents")
    with op.batch_alter_table("documents", recreate="always") as batch_op:
        batch_op.add_column(
            sa.Column("content_hash", sa.String(), nullable=False, server_default="")
        )
        batch_op.add_column(
            sa.Column("version", sa.Integer(), nullable=False, server_default="1")
        )
    op.create_index(
        "idx_documents_scope_key",
        "documents",
        ["tenant_id", "namespace", "app_id", "user_id", "document_key", "version"],
    )
    with op.batch_alter_table("memory_evidence", recreate="always") as batch_op:
        batch_op.add_column(sa.Column("document_version", sa.Integer()))
