from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from src.proctoring.events import EventType, ReviewStatus, Severity


class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: int
    student_id: int
    exam_id: int
    event_type: EventType
    severity: Severity
    confidence: float | None
    duration_seconds: float | None
    occurred_at: datetime
    details: dict
    has_evidence: bool = False
    review_status: ReviewStatus
    reviewed_by_id: int | None
    reviewed_at: datetime | None
    review_notes: str | None
    student_name: str | None = None
    student_number: str | None = None
    exam_title: str | None = None


class EventReview(BaseModel):
    review_status: ReviewStatus
    notes: str | None = Field(default=None, max_length=5000)


class EventPage(BaseModel):
    total: int
    items: list[EventOut]
