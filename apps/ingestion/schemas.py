from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from ninja import Schema
from pydantic import Field


class DocumentUrlIn(Schema):
    url: str
    force_reindex: bool = False


class DocumentIntakeOut(Schema):
    document_id: UUID
    status: str
    deduplicated: bool = False


class ManualTextIntakeOut(Schema):
    document_id: UUID
    status: str
    deduplicated: bool = False
    attachments: list[DocumentIntakeOut] = Field(default_factory=list)


class ChildDocumentSummaryOut(Schema):
    id: UUID
    source_type: str
    source_uri: str
    status: str
    semantic_score: float | None
    created_at: datetime


class DocumentOut(Schema):
    id: UUID
    topic_id: UUID
    parent_document_id: UUID | None = None
    source_type: str
    source_uri: str
    content_hash: str
    status: str
    schema_version_applied: int
    semantic_score: float | None
    extracted_metadata: dict[str, Any]
    validation_report: dict[str, Any]
    child_documents: list[ChildDocumentSummaryOut] = Field(default_factory=list)
    comment_count: int = 0
    history_count: int = 0
    created_at: datetime
    updated_at: datetime


class CommentCreateIn(Schema):
    content: str = Field(..., min_length=1)
    author: str = Field(default="", max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CommentUpdateIn(Schema):
    content: str | None = None
    author: str | None = Field(default=None, max_length=128)
    metadata: dict[str, Any] | None = None


class CommentOut(Schema):
    id: UUID
    document_id: UUID
    topic_id: UUID
    author: str
    content: str
    metadata: dict[str, Any]
    status: str
    validation_report: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class HistoryRecordCreateIn(Schema):
    content: str = Field(..., min_length=1)
    title: str = Field(default="", max_length=255)
    event_date: datetime | None = None
    actor: str = Field(default="", max_length=128)
    snapshot: dict[str, Any] = Field(default_factory=dict)


class HistoryRecordOut(Schema):
    id: UUID
    document_id: UUID
    topic_id: UUID
    record_type: str
    event_date: datetime | None
    title: str
    content: str
    snapshot: dict[str, Any]
    actor: str
    status: str
    semantic_score: float | None
    validation_report: dict[str, Any]
    created_at: datetime
    updated_at: datetime
