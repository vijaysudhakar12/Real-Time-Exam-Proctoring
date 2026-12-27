"""FastAPI dependencies: database sessions and role-based authentication."""
from __future__ import annotations

from typing import Iterator

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from config import settings
from src.authentication.tokens import ADMIN_ROLE, STUDENT_ROLE, TokenError, decode_access_token
from src.database.models import AdminUser, Student

bearer_scheme = HTTPBearer(auto_error=False)


def get_db(request: Request) -> Iterator[Session]:
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


def _unauthorized(detail: str = "Not authenticated.") -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"})


def token_payload(credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme)) -> dict:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized()
    try:
        return decode_access_token(credentials.credentials, settings.SECRET_KEY, settings.JWT_ALGORITHM)
    except TokenError as exc:
        raise _unauthorized(str(exc)) from exc


def student_from_payload(db: Session, payload: dict) -> Student:
    if payload.get("role") != STUDENT_ROLE:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Student access required.")
    student = db.get(Student, int(payload["sub"]))
    if student is None or not student.is_active:
        raise _unauthorized("Account is inactive or no longer exists.")
    return student


def get_current_student(payload: dict = Depends(token_payload), db: Session = Depends(get_db)) -> Student:
    return student_from_payload(db, payload)


def get_current_admin(payload: dict = Depends(token_payload), db: Session = Depends(get_db)) -> AdminUser:
    if payload.get("role") != ADMIN_ROLE:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Administrator access required.")
    admin = db.get(AdminUser, int(payload["sub"]))
    if admin is None or not admin.is_active:
        raise _unauthorized("Account is inactive or no longer exists.")
    return admin
