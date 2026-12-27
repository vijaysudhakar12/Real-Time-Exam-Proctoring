from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class DashboardStats(BaseModel):
    total_students: int
    active_students: int
    students_with_face_profile: int
    total_exams: int
    published_exams: int
    active_sessions: int
    completed_sessions: int
    total_events: int
    pending_reviews: int
    events_by_type: dict[str, int]
    events_by_severity: dict[str, int]
    events_by_review_status: dict[str, int]
    events_last_7_days: dict[str, int]


class StudentAdminUpdate(BaseModel):
    is_active: bool


class SessionSummary(BaseModel):
    session_id: int
    student_id: int
    student_name: str
    student_number: str
    exam_id: int
    exam_title: str
    status: str
    started_at: datetime | None
    submitted_at: datetime | None
    deadline_at: datetime | None
    score: float | None = None
    percentage: float | None = None
    passed: bool | None = None
    event_count: int = 0
    high_severity_count: int = 0
    pending_review_count: int = 0
    risk_score: float | None = None


class LiveSession(BaseModel):
    session_id: int
    student_name: str
    student_number: str
    exam_title: str
    connected: bool
    last_frame_at: datetime | None
    remaining_seconds: int | None
    face_count: int | None = None
    status_level: str | None = None
    status_messages: list[str] = []
    event_count: int = 0


class TerminateRequest(BaseModel):
    reason: str = Field(min_length=3, max_length=2000)


class RetentionResult(BaseModel):
    evidence_files_deleted: int
    events_deleted: int
