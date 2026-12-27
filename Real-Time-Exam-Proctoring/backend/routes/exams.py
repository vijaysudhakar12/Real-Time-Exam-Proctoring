"""Student-facing exam and session endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from backend.deps import get_current_student, get_db
from backend.routes.uploads import read_image_upload
from backend.schemas.exam import ExamForStudent, QuestionStudentOut
from backend.schemas.session import (
    AnswerIn,
    AnswerOut,
    SessionCreate,
    SessionOut,
    SessionQuestions,
    SubmissionOut,
)
from backend.schemas.student import FaceVerificationOut
from backend.services import exam_service, face_service
from backend.services.errors import Conflict
from src.database.models import SessionStatus, Student

router = APIRouter(tags=["exams"])


@router.get("/exams", response_model=list[ExamForStudent])
def list_exams(student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    return exam_service.list_exams_for_student(db, student)


@router.get("/exams/{exam_id}", response_model=ExamForStudent)
def get_exam(exam_id: int, student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    exam = exam_service.get_student_exam(db, exam_id)
    session = next((s for s in student.sessions if s.exam_id == exam_id), None)
    return exam_service.exam_out(exam, ExamForStudent, session_id=session.id if session else None,
                                 session_status=session.status if session else None)


@router.post("/exams/{exam_id}/sessions", response_model=SessionOut)
def open_session(exam_id: int, data: SessionCreate, student: Student = Depends(get_current_student),
                 db: Session = Depends(get_db)):
    return exam_service.session_out(exam_service.get_or_create_session(db, student, exam_id, data.monitoring_consent))


@router.get("/sessions/{session_id}", response_model=SessionOut)
def get_session(session_id: int, student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    return exam_service.session_out(exam_service.get_owned_session(db, student, session_id))


@router.post("/sessions/{session_id}/verify-face", response_model=FaceVerificationOut)
async def verify_face(session_id: int, file: UploadFile = File(...),
                      student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    session = exam_service.get_owned_session(db, student, session_id)
    if session.status != SessionStatus.NOT_STARTED:
        raise Conflict("Identity can only be verified before the exam starts.")
    image = await read_image_upload(file)
    result = await run_in_threadpool(face_service.verify_student_face, student, image)
    exam_service.record_identity_verification(db, session, result)
    message = ("Identity verified. You can start the exam." if result.verified else
               "Your face did not match your registered photo. Improve the lighting, face the camera and try again. "
               "If it keeps failing, contact the exam office.")
    return FaceVerificationOut(verified=result.verified, distance=result.distance, threshold=result.threshold,
                               confidence=result.confidence, message=message)


@router.post("/sessions/{session_id}/start", response_model=SessionOut)
def start_session(session_id: int, student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    session = exam_service.get_owned_session(db, student, session_id)
    return exam_service.session_out(exam_service.start_session(db, session))


@router.get("/sessions/{session_id}/questions", response_model=SessionQuestions)
def get_questions(session_id: int, student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    session = exam_service.get_owned_session(db, student, session_id)
    questions, answers = exam_service.session_questions(session)
    return SessionQuestions(session=exam_service.session_out(session),
                            questions=[QuestionStudentOut.model_validate(q) for q in questions], answers=answers)


@router.put("/sessions/{session_id}/answers/{question_id}", response_model=AnswerOut)
def save_answer(session_id: int, question_id: int, data: AnswerIn,
                student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    session = exam_service.get_owned_session(db, student, session_id)
    record = exam_service.save_answer(db, session, question_id, data.answer)
    return AnswerOut(question_id=question_id, answer=record.answer_text, saved_at=record.updated_at)


@router.post("/sessions/{session_id}/submit", response_model=SubmissionOut)
def submit(session_id: int, student: Student = Depends(get_current_student), db: Session = Depends(get_db)):
    session = exam_service.get_owned_session(db, student, session_id)
    session = exam_service.submit_session(db, session)
    return SubmissionOut(session=exam_service.session_out(session), result=exam_service.result_out(session))
