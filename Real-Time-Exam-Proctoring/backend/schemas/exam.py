from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.database.models import QuestionType, SessionStatus


class QuestionBase(BaseModel):
    question_type: QuestionType
    text: str = Field(min_length=1, max_length=5000)
    options: list[str] | None = None
    marks: float = Field(default=1.0, gt=0, le=100)
    position: int | None = Field(default=None, ge=0)


class QuestionCreate(QuestionBase):
    correct_answer: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def _check(self) -> "QuestionCreate":
        if self.question_type == QuestionType.MULTIPLE_CHOICE:
            options = [o.strip() for o in (self.options or []) if o and o.strip()]
            if len(options) < 2:
                raise ValueError("Multiple-choice questions need at least two options.")
            if len(set(options)) != len(options):
                raise ValueError("Options must be unique.")
            if self.correct_answer not in options:
                raise ValueError("The correct answer must be one of the options.")
            self.options = options
        elif self.question_type == QuestionType.TRUE_FALSE:
            self.options = ["True", "False"]
            if self.correct_answer not in ("True", "False"):
                raise ValueError("True/false questions need a correct answer of True or False.")
        else:
            self.options = None
        return self


class QuestionUpdate(BaseModel):
    text: str | None = Field(default=None, min_length=1, max_length=5000)
    options: list[str] | None = None
    correct_answer: str | None = None
    marks: float | None = Field(default=None, gt=0, le=100)
    position: int | None = Field(default=None, ge=0)


class QuestionStudentOut(BaseModel):
    """What a student sees: never includes the correct answer."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    position: int
    question_type: QuestionType
    text: str
    options: list[str] | None
    marks: float


class QuestionAdminOut(QuestionStudentOut):
    correct_answer: str | None


class ExamCreate(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    description: str = Field(default="", max_length=5000)
    instructions: str = Field(default="", max_length=10000)
    duration_minutes: int = Field(gt=0, le=600)
    pass_percentage: float = Field(default=50.0, ge=0, le=100)
    is_published: bool = False
    available_from: datetime | None = None
    available_until: datetime | None = None

    @model_validator(mode="after")
    def _window(self):
        if self.available_from and self.available_until and self.available_from >= self.available_until:
            raise ValueError("available_from must be before available_until.")
        return self


class ExamUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=3, max_length=200)
    description: str | None = Field(default=None, max_length=5000)
    instructions: str | None = Field(default=None, max_length=10000)
    duration_minutes: int | None = Field(default=None, gt=0, le=600)
    pass_percentage: float | None = Field(default=None, ge=0, le=100)
    is_published: bool | None = None
    available_from: datetime | None = None
    available_until: datetime | None = None


class ExamOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    description: str
    instructions: str
    duration_minutes: int
    pass_percentage: float
    is_published: bool
    available_from: datetime | None
    available_until: datetime | None
    question_count: int = 0
    total_marks: float = 0.0


class ExamForStudent(ExamOut):
    session_id: int | None = None
    session_status: SessionStatus | None = None


class ExamAdminOut(ExamOut):
    created_at: datetime
    questions: list[QuestionAdminOut] = []
    session_count: int = 0
