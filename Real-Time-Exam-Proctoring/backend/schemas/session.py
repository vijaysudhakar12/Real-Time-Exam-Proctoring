from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.exam import QuestionStudentOut
from src.database.models import SessionStatus


class SessionCreate(BaseModel):
    monitoring_consent: bool = Field(description="Student agrees to webcam monitoring for this exam.")


class SessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    exam_id: int
    exam_title: str
    status: SessionStatus
    monitoring_consent_at: datetime | None
    identity_verified_at: datetime | None
    started_at: datetime | None
    deadline_at: datetime | None
    submitted_at: datetime | None
    remaining_seconds: int | None = None
    duration_minutes: int


class AnswerIn(BaseModel):
    answer: str = Field(default="", max_length=10000)


class AnswerOut(BaseModel):
    question_id: int
    answer: str
    saved_at: datetime


class SessionQuestions(BaseModel):
    session: SessionOut
    questions: list[QuestionStudentOut]
    answers: dict[int, str]


class ResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    score: float
    max_score: float
    percentage: float
    passed: bool
    needs_manual_grading: bool
    graded_at: datetime


class SubmissionOut(BaseModel):
    session: SessionOut
    result: ResultOut | None


class HistoryItem(BaseModel):
    session: SessionOut
    result: ResultOut | None
