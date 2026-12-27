from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from backend.deps import get_current_student, get_db
from backend.routes.uploads import read_image_upload
from backend.schemas.session import HistoryItem
from backend.schemas.student import ConsentRequest, FaceProfileStatus, StudentOut, StudentUpdate
from backend.services import auth_service, exam_service, face_service
from backend.services.errors import BadRequest
from config import settings
from src.database.models import Student
from src.utils.time import utcnow

router = APIRouter(prefix="/students/me", tags=["student profile"])


@router.get("", response_model=StudentOut)
def get_profile(student: Student = Depends(get_current_student)):
    return auth_service.student_out(student)


@router.patch("", response_model=StudentOut)
def update_profile(data: StudentUpdate, student: Student = Depends(get_current_student),
                   db: Session = Depends(get_db)):
    return auth_service.student_out(auth_service.update_student(db, student, data))


@router.post("/consent", response_model=StudentOut)
def set_biometric_consent(data: ConsentRequest, student: Student = Depends(get_current_student),
                          db: Session = Depends(get_db)):
    """Record or withdraw consent. Withdrawing consent deletes the stored face profile."""
    if data.biometric_consent:
        student.biometric_consent_at = student.biometric_consent_at or utcnow()
    else:
        student.biometric_consent_at = None
        student.face_profile = None
    db.commit()
    db.refresh(student)
    return auth_service.student_out(student)


@router.get("/face", response_model=FaceProfileStatus)
def face_status(student: Student = Depends(get_current_student)):
    profile = student.face_profile
    if profile is None:
        return FaceProfileStatus(registered=False)
    return FaceProfileStatus(registered=True, model_name=profile.model_name, sample_count=profile.sample_count,
                             updated_at=profile.updated_at)


@router.post("/face", response_model=FaceProfileStatus, status_code=status.HTTP_201_CREATED)
async def register_face(files: list[UploadFile] = File(...), student: Student = Depends(get_current_student),
                        db: Session = Depends(get_db)):
    if len(files) > settings.FACE_REGISTRATION_MAX_IMAGES:
        raise BadRequest(f"Upload at most {settings.FACE_REGISTRATION_MAX_IMAGES} photos.")
    images = [await read_image_upload(f) for f in files]
    profile = await run_in_threadpool(face_service.register_face, db, student, images)
    return FaceProfileStatus(registered=True, model_name=profile.model_name, sample_count=profile.sample_count,
                             updated_at=profile.updated_at)


@router.delete("/face", status_code=status.HTTP_204_NO_CONTENT)
def delete_face(student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    face_service.delete_face_profile(db, student)


@router.get("/history", response_model=list[HistoryItem])
def exam_history(student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    for session in student.sessions:
        exam_service.expire_if_needed(db, session)
    sessions = sorted(student.sessions, key=lambda s: s.created_at, reverse=True)
    return [HistoryItem(session=exam_service.session_out(s), result=exam_service.result_out(s)) for s in sessions]
