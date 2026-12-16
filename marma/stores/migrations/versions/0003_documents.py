"""Add document versions, chunks, and per-memory evidence.

Revision ID: 0003_documents
Revises: 0002_generalized_memories
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_documents"
down_revision: str | None = "0002_generalized_memories"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("memories", sa.Column("rule_key", sa.String(), nullable=True))
    op.add_column("memories", sa.Column("retirement_reason", sa.String(), nullable=True))

    op.create_table(
        "documents",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("app_id", sa.String(), nullable=True),
        sa.Column("namespace", sa.String(), nullable=False),
        sa.Column("document_key", sa.String(), nullable=False),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("content_hash", sa.String(), nullable=False),
        sa.Column("source_uri", sa.String(), nullable=True),
        sa.Column("effective_at", sa.String(), nullable=True),
        sa.Column("ingested_at", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "tenant_id",
            "user_id",
            "app_id",
            "namespace",
            "document_key",
            "version",
            name="uq_documents_scope_version",
        ),
    )
    op.create_index(
        "idx_documents_scope_key",
        "documents",
        ["tenant_id", "namespace", "app_id", "user_id", "document_key", "version"],
    )

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("document_id", sa.String(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("section", sa.String(), nullable=True),
        sa.Column("page", sa.Integer(), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_document_chunks_doc", "document_chunks", ["document_id", "ordinal"])

    op.create_table(
        "memory_evidence",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("memory_id", sa.String(), nullable=False),
        sa.Column("origin_kind", sa.String(), nullable=False),
        sa.Column("source_id", sa.String(), nullable=False),
        sa.Column("document_id", sa.String(), nullable=True),
        sa.Column("chunk_id", sa.String(), nullable=True),
        sa.Column("quote", sa.Text(), nullable=True),
        sa.Column("section", sa.String(), nullable=True),
        sa.Column("page", sa.Integer(), nullable=True),
        sa.Column("document_title", sa.String(), nullable=True),
        sa.Column("document_version", sa.Integer(), nullable=True),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.String(), nullable=False),
        sa.Column("withdrawn_at", sa.String(), nullable=True),
        sa.ForeignKeyConstraint(["memory_id"], ["memories.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_memory_evidence_memory", "memory_evidence", ["memory_id", "active"])
    op.create_index(
        "idx_memory_evidence_document", "memory_evidence", ["document_id", "active"]
    )


def downgrade() -> None:
    op.drop_index("idx_memory_evidence_document", table_name="memory_evidence")
    op.drop_index("idx_memory_evidence_memory", table_name="memory_evidence")
    op.drop_table("memory_evidence")
    op.drop_index("idx_document_chunks_doc", table_name="document_chunks")
    op.drop_table("document_chunks")
    op.drop_index("idx_documents_scope_key", table_name="documents")
    op.drop_table("documents")
    op.drop_column("memories", "retirement_reason")
    op.drop_column("memories", "rule_key")
