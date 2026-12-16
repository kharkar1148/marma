"""SQLAlchemy ORM mappings for Marma's SQLite store."""

from sqlalchemy import (
    Boolean,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class MetaRow(Base):
    __tablename__ = "meta"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    value: Mapped[str] = mapped_column(String, nullable=False)


class MemoryRow(Base):
    __tablename__ = "memories"
    __table_args__ = (
        Index(
            "idx_memories_scope",
            "tenant_id",
            "namespace",
            "app_id",
            "user_id",
            "status",
        ),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False)
    user_id: Mapped[str | None] = mapped_column(String)
    app_id: Mapped[str | None] = mapped_column(String)
    namespace: Mapped[str] = mapped_column(String, nullable=False)
    trigger_condition: Mapped[str] = mapped_column(String, nullable=False)
    lesson: Mapped[str] = mapped_column(String, nullable=False)
    tags: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'[]'"))
    salience: Mapped[float] = mapped_column(Float, nullable=False)
    horizon: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False)
    reinforcement_count: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    updated_at: Mapped[str] = mapped_column(String, nullable=False)
    last_reinforced_at: Mapped[str | None] = mapped_column(String)
    expires_at: Mapped[str | None] = mapped_column(String)
    abstraction_level: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    links: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'[]'"))
    embedding: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    rule_key: Mapped[str | None] = mapped_column(String)
    retirement_reason: Mapped[str | None] = mapped_column(String)


class DocumentRow(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "user_id",
            "app_id",
            "namespace",
            "document_key",
            "version",
            name="uq_documents_scope_version",
        ),
        Index(
            "idx_documents_scope_key",
            "tenant_id",
            "namespace",
            "app_id",
            "user_id",
            "document_key",
            "version",
        ),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False)
    user_id: Mapped[str | None] = mapped_column(String)
    app_id: Mapped[str | None] = mapped_column(String)
    namespace: Mapped[str] = mapped_column(String, nullable=False)
    document_key: Mapped[str] = mapped_column(String, nullable=False)
    title: Mapped[str] = mapped_column(String, nullable=False)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String, nullable=False)
    source_uri: Mapped[str | None] = mapped_column(String)
    effective_at: Mapped[str | None] = mapped_column(String)
    ingested_at: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(
        String, nullable=False, default="ready", server_default="ready"
    )
    error: Mapped[str | None] = mapped_column(Text)
    processing_stats: Mapped[str | None] = mapped_column(Text)


class DocumentChunkRow(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (Index("idx_document_chunks_doc", "document_id", "ordinal"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    section: Mapped[str | None] = mapped_column(String)
    page: Mapped[int | None] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text, nullable=False)


class MemoryEvidenceRow(Base):
    __tablename__ = "memory_evidence"
    __table_args__ = (
        Index("idx_memory_evidence_memory", "memory_id", "active"),
        Index("idx_memory_evidence_document", "document_id", "active"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    memory_id: Mapped[str] = mapped_column(
        String, ForeignKey("memories.id", ondelete="CASCADE"), nullable=False
    )
    origin_kind: Mapped[str] = mapped_column(String, nullable=False)
    source_id: Mapped[str] = mapped_column(String, nullable=False)
    document_id: Mapped[str | None] = mapped_column(String)
    chunk_id: Mapped[str | None] = mapped_column(String)
    quote: Mapped[str | None] = mapped_column(Text)
    section: Mapped[str | None] = mapped_column(String)
    page: Mapped[int | None] = mapped_column(Integer)
    document_title: Mapped[str | None] = mapped_column(String)
    document_version: Mapped[int | None] = mapped_column(Integer)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    withdrawn_at: Mapped[str | None] = mapped_column(String)
