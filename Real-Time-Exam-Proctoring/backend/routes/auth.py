from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.deps import get_db
from backend.schemas.auth import AdminLogin, StudentLogin, TokenResponse
from backend.schemas.student import StudentCreate, StudentOut
from backend.services import auth_service

router = APIRouter(prefix="/auth", tags=["authentication"])


@router.post("/students/register", response_model=StudentOut, status_code=status.HTTP_201_CREATED)
def register_student(data: StudentCreate, db: Session = Depends(get_db)):
    return auth_service.student_out(auth_service.register_student(db, data))


@router.post("/students/login", response_model=TokenResponse)
def login_student(data: StudentLogin, db: Session = Depends(get_db)):
    return auth_service.student_token(auth_service.authenticate_student(db, data.email, data.password))


@router.post("/admin/login", response_model=TokenResponse)
def login_admin(data: AdminLogin, db: Session = Depends(get_db)):
    return auth_service.admin_token(auth_service.authenticate_admin(db, data.username, data.password))
