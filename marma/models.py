from datetime import datetime
from enum import StrEnum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

ScalarValue = str | int | float | bool | None


class Horizon(StrEnum):
    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"


class MemoryStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"
    RETIRED = "retired"


class DocumentKind(StrEnum):
    SOP = "sop"
    POLICY = "policy"
    CONTRACT = "contract"
    EMAIL = "email"
    NOTE = "note"
    OTHER = "other"


DocumentStatus = Literal["pending", "processing", "ready", "failed"]


class DocumentProcessingStats(BaseModel):
    chunks_total: int = 0
    chunks_processed: int = 0
    procedures_extracted: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    embedding_calls: int = 0
    embedded_texts: int = 0
    duration_seconds: float = 0.0


class Scope(BaseModel):
    tenant_id: str
    user_id: str | None = None
    app_id: str | None = None
    namespace: str = "default"


class EventPayload(BaseModel):
    scope: Scope
    event_type: str
    title: str | None = None
    description: str | None = None
    location: str | None = None
    attendees: list[str] = Field(default_factory=list)
    data: dict[str, ScalarValue] = Field(default_factory=dict)
    occurred_at: datetime | None = None


class WisdomCandidate(BaseModel):
    trigger_condition: str
    lesson: str
    salience: float = Field(ge=0.0, le=1.0)
    horizon: Horizon = Horizon.LONG_TERM
    ttl_seconds: int | None = Field(default=None, gt=0)
    tags: list[str] = Field(default_factory=list)


class ExplicitMemory(BaseModel):
    trigger_condition: str = ""
    lesson: str = ""
    tags: list[str] = Field(default_factory=list)
    specific_anchors: list[str] = Field(default_factory=list, max_length=3)
    generic: WisdomCandidate | None = Field(
        description="A bounded reusable generalization when requested, otherwise null."
    )


class MemoryLinkType(StrEnum):
    SUPERSEDED_BY = "superseded_by"
    SUPPORTED_BY = "supported_by"


class MemoryLink(BaseModel):
    type: MemoryLinkType
    memory_id: str


class WisdomRecord(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    scope: Scope
    trigger_condition: str
    lesson: str
    tags: list[str] = Field(default_factory=list)
    salience: float = Field(ge=0.0, le=1.0)
    horizon: Horizon = Horizon.LONG_TERM
    status: MemoryStatus = MemoryStatus.ACTIVE
    reinforcement_count: int = 0
    created_at: datetime
    updated_at: datetime
    last_reinforced_at: datetime | None = None
    expires_at: datetime | None = None
    abstraction_level: Literal[0, 1] = 0
    links: list[MemoryLink] = Field(default_factory=list)
    rule_key: str | None = None
    retirement_reason: str | None = None


class DocumentVersion(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    scope: Scope
    document_key: str
    title: str
    kind: DocumentKind
    version: int
    content_hash: str
    source_uri: str | None = None
    effective_at: datetime | None = None
    ingested_at: datetime
    status: DocumentStatus = "ready"
    error: str | None = None
    stats: DocumentProcessingStats | None = None


class DocumentChunk(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    document_id: str
    ordinal: int
    text: str
    section: str | None = None
    page: int | None = None


class MemoryEvidence(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    memory_id: str
    origin_kind: Literal["manual", "event", "experience", "document", "legacy"]
    source_id: str
    document_id: str | None = None
    chunk_id: str | None = None
    quote: str | None = None
    section: str | None = None
    page: int | None = None
    document_title: str | None = None
    document_version: int | None = None
    active: bool = True
    created_at: datetime
    withdrawn_at: datetime | None = None


class RecallHit(BaseModel):
    record: WisdomRecord
    score: float
    source: Literal["vector", "lexical", "hybrid"] = "hybrid"
    evidence: list[MemoryEvidence] = Field(default_factory=list)
