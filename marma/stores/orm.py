"""SQLAlchemy ORM mappings for Marma's SQLite store."""

from sqlalchemy import Float, Index, Integer, LargeBinary, String, Text, text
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
