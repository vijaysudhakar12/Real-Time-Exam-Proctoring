from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.schemas.auth import TokenResponse
from backend.schemas.student import StudentCreate, StudentOut, StudentUpdate
from backend.services.errors import BadRequest, Conflict, TooManyRequests, Unauthorized
from config import settings
from src.authentication.passwords import hash_password, needs_rehash, password_problems, verify_password
from src.authentication.rate_limit import LoginRateLimiter
from src.authentication.tokens import ADMIN_ROLE, STUDENT_ROLE, create_access_token
from src.database.models import AdminUser, Student
from src.utils.time import utcnow

login_limiter = LoginRateLimiter(settings.LOGIN_MAX_ATTEMPTS, settings.LOGIN_LOCKOUT_MINUTES * 60)
_INVALID = "Email or password is incorrect."
# Verifying against a dummy hash keeps response time similar for unknown accounts.
_DUMMY_HASH = hash_password("dummy-password-for-timing-1")


def student_out(student: Student) -> StudentOut:
    out = StudentOut.model_validate(student)
    out.has_face_profile = student.face_profile is not None
    return out


def register_student(db: Session, data: StudentCreate) -> Student:
    email = data.email.lower()
    if db.scalar(select(Student.id).where(func.lower(Student.email) == email)):
        raise Conflict("An account with this email already exists.")
    if db.scalar(select(Student.id).where(Student.student_number == data.student_number)):
        raise Conflict("This student number is already registered.")
    student = Student(
        student_number=data.student_number,
        full_name=data.full_name,
        email=email,
        hashed_password=hash_password(data.password),
    )
    db.add(student)
    db.commit()
    db.refresh(student)
    return student


def authenticate_student(db: Session, email: str, password: str) -> Student:
    key = f"student:{email.lower()}"
    if login_limiter.is_locked(key):
        raise TooManyRequests("Too many failed sign-in attempts. Try again later.")
    student = db.scalar(select(Student).where(func.lower(Student.email) == email.lower()))
    if student is None:
        verify_password(password, _DUMMY_HASH)
        login_limiter.record_failure(key)
        raise Unauthorized(_INVALID)
    if not verify_password(password, student.hashed_password):
        login_limiter.record_failure(key)
        raise Unauthorized(_INVALID)
    if not student.is_active:
        raise Unauthorized("This account has been deactivated. Contact your examination office.")
    login_limiter.reset(key)
    if needs_rehash(student.hashed_password):
        student.hashed_password = hash_password(password)
    student.last_login_at = utcnow()
    db.commit()
    return student


def authenticate_admin(db: Session, username: str, password: str) -> AdminUser:
    key = f"admin:{username.lower()}"
    if login_limiter.is_locked(key):
        raise TooManyRequests("Too many failed sign-in attempts. Try again later.")
    admin = db.scalar(select(AdminUser).where(func.lower(AdminUser.username) == username.lower()))
    if admin is None:
        verify_password(password, _DUMMY_HASH)
        login_limiter.record_failure(key)
        raise Unauthorized("Username or password is incorrect.")
    if not verify_password(password, admin.hashed_password) or not admin.is_active:
        login_limiter.record_failure(key)
        raise Unauthorized("Username or password is incorrect.")
    login_limiter.reset(key)
    admin.last_login_at = utcnow()
    db.commit()
    return admin


def issue_token(user_id: int, role: str, display_name: str) -> TokenResponse:
    token = create_access_token(
        user_id, role, settings.SECRET_KEY, settings.JWT_ALGORITHM, settings.ACCESS_TOKEN_EXPIRE_MINUTES
    )
    return TokenResponse(
        access_token=token,
        role=role,
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user_id=user_id,
        display_name=display_name,
    )


def student_token(student: Student) -> TokenResponse:
    return issue_token(student.id, STUDENT_ROLE, student.full_name)


def admin_token(admin: AdminUser) -> TokenResponse:
    return issue_token(admin.id, ADMIN_ROLE, admin.full_name or admin.username)


def update_student(db: Session, student: Student, data: StudentUpdate) -> Student:
    if data.full_name is not None:
        student.full_name = " ".join(data.full_name.split())
    if data.new_password is not None:
        if not data.current_password or not verify_password(data.current_password, student.hashed_password):
            raise BadRequest("Current password is incorrect.")
        student.hashed_password = hash_password(data.new_password)
    db.commit()
    db.refresh(student)
    return student


def create_admin(db: Session, username: str, email: str, password: str, full_name: str = "",
                 superuser: bool = True) -> AdminUser:
    problems = password_problems(password)
    if problems:
        raise BadRequest(" ".join(problems))
    if db.scalar(select(AdminUser.id).where(func.lower(AdminUser.username) == username.lower())):
        raise Conflict("An administrator with this username already exists.")
    admin = AdminUser(
        username=username,
        email=email.lower(),
        full_name=full_name,
        hashed_password=hash_password(password),
        is_superuser=superuser,
    )
    db.add(admin)
    db.commit()
    db.refresh(admin)
    return admin
