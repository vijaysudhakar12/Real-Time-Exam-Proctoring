from __future__ import annotations

import re
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from src.authentication.passwords import password_problems


class StudentCreate(BaseModel):
    student_number: str = Field(min_length=3, max_length=32)
    full_name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

    @field_validator("student_number")
    @classmethod
    def _number(cls, value: str) -> str:
        value = value.strip().upper()
        if not re.fullmatch(r"[A-Z0-9\-]+", value):
            raise ValueError("Student number may contain only letters, digits and hyphens.")
        return value

    @field_validator("full_name")
    @classmethod
    def _name(cls, value: str) -> str:
        value = " ".join(value.split())
        if any(ch in value for ch in "<>{}"):
            raise ValueError("Name contains invalid characters.")
        return value

    @field_validator("password")
    @classmethod
    def _password(cls, value: str) -> str:
        problems = password_problems(value)
        if problems:
            raise ValueError(" ".join(problems))
        return value


class StudentUpdate(BaseModel):
    full_name: str | None = Field(default=None, min_length=2, max_length=120)
    current_password: str | None = Field(default=None, max_length=128)
    new_password: str | None = Field(default=None, max_length=128)

    @field_validator("new_password")
    @classmethod
    def _password(cls, value: str | None) -> str | None:
        if value is not None:
            problems = password_problems(value)
            if problems:
                raise ValueError(" ".join(problems))
        return value


class StudentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    student_number: str
    full_name: str
    email: EmailStr
    is_active: bool
    biometric_consent_at: datetime | None
    created_at: datetime
    has_face_profile: bool = False


class ConsentRequest(BaseModel):
    biometric_consent: bool


class FaceProfileStatus(BaseModel):
    registered: bool
    model_name: str | None = None
    sample_count: int | None = None
    updated_at: datetime | None = None


class FaceVerificationOut(BaseModel):
    verified: bool
    distance: float
    threshold: float
    confidence: float
    message: str
