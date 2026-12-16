"""Allow multiple independent sources with the same document key.

Revision ID: 0006_independent_document_sources
Revises: 0005_document_usage
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0006_independent_document_sources"
down_revision: str | None = "0005_document_usage"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("documents", recreate="always") as batch_op:
        batch_op.drop_constraint("uq_documents_scope_version", type_="unique")


def downgrade() -> None:
    # Independent sources can share keys, so a safe downgrade cannot restore the
    # old uniqueness constraint without potentially discarding user data.
    pass
