"""Administrator endpoints. Every route requires an admin token."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from backend.deps import get_current_admin, get_db
from backend.schemas.admin import (
    DashboardStats,
    LiveSession,
    RetentionResult,
    SessionSummary,
    StudentAdminUpdate,
    TerminateRequest,
)
from backend.schemas.event import EventOut, EventPage, EventReview
from backend.schemas.exam import (
    ExamAdminOut,
    ExamCreate,
    ExamUpdate,
    QuestionAdminOut,
    QuestionCreate,
    QuestionUpdate,
)
from backend.schemas.student import StudentOut
from backend.services import auth_service, exam_service, face_service, report_service, retention_service
from backend.services.errors import Conflict, NotFound
from backend.services.proctoring_service import live_registry, read_evidence
from src.database.models import AdminUser, Exam, ExamSession, Question, SessionStatus, Student
from src.proctoring.events import EventType, ReviewStatus, Severity

audit = logging.getLogger("audit")
router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(get_current_admin)])


# ------------------------------------------------------------------ overview
@router.get("/dashboard/stats", response_model=DashboardStats)
def stats(db: Session = Depends(get_db)):
    return report_service.dashboard_stats(db)


# ------------------------------------------------------------------ students
@router.get("/students", response_model=list[StudentOut])
def list_students(q: str | None = Query(None, max_length=100), limit: int = Query(200, le=1000),
                  db: Session = Depends(get_db)):
    stmt = select(Student).order_by(Student.created_at.desc()).limit(limit)
    if q:
        like = f"%{q.lower()}%"
        stmt = stmt.where(or_(func.lower(Student.full_name).like(like), func.lower(Student.email).like(like),
                              func.lower(Student.student_number).like(like)))
    return [auth_service.student_out(s) for s in db.scalars(stmt).all()]


def _student(db: Session, student_id: int) -> Student:
    student = db.get(Student, student_id)
    if student is None:
        raise NotFound("Student not found.")
    return student


@router.patch("/students/{student_id}", response_model=StudentOut)
def update_student(student_id: int, data: StudentAdminUpdate, db: Session = Depends(get_db),
                   admin: AdminUser = Depends(get_current_admin)):
    student = _student(db, student_id)
    student.is_active = data.is_active
    db.commit()
    audit.info("admin=%s set student=%s active=%s", admin.id, student_id, data.is_active)
    return auth_service.student_out(student)


@router.delete("/students/{student_id}/face", status_code=status.HTTP_204_NO_CONTENT)
def delete_student_face(student_id: int, db: Session = Depends(get_db),
                        admin: AdminUser = Depends(get_current_admin)):
    face_service.delete_face_profile(db, _student(db, student_id))
    audit.info("admin=%s deleted face profile of student=%s", admin.id, student_id)


@router.delete("/students/{student_id}", status_code=status.HTTP_204_NO_CONTENT)
def erase_student(student_id: int, db: Session = Depends(get_db), admin: AdminUser = Depends(get_current_admin)):
    """Permanently erase a student and all related data (sessions, answers, events, evidence, biometrics)."""
    retention_service.erase_student(db, _student(db, student_id))
    audit.info("admin=%s erased student=%s", admin.id, student_id)


@router.get("/students/{student_id}/sessions", response_model=list[SessionSummary])
def student_history(student_id: int, db: Session = Depends(get_db)):
    _student(db, student_id)
    return report_service.session_summaries(db, student_id=student_id)


# --------------------------------------------------------------------- exams
def _exam_admin_out(exam: Exam) -> ExamAdminOut:
    return exam_service.exam_out(
        exam, ExamAdminOut, created_at=exam.created_at,
        questions=[QuestionAdminOut.model_validate(q) for q in exam.questions],
        session_count=len(exam.sessions),
    )


@router.get("/exams", response_model=list[ExamAdminOut])
def list_exams(db: Session = Depends(get_db)):
    return [_exam_admin_out(e) for e in db.scalars(select(Exam).order_by(Exam.created_at.desc())).all()]


@router.post("/exams", response_model=ExamAdminOut, status_code=status.HTTP_201_CREATED)
def create_exam(data: ExamCreate, db: Session = Depends(get_db), admin: AdminUser = Depends(get_current_admin)):
    if data.is_published:
        data.is_published = False  # publish after adding questions
    return _exam_admin_out(exam_service.create_exam(db, data, admin))


@router.get("/exams/{exam_id}", response_model=ExamAdminOut)
def get_exam(exam_id: int, db: Session = Depends(get_db)):
    return _exam_admin_out(exam_service.get_exam(db, exam_id))


@router.patch("/exams/{exam_id}", response_model=ExamAdminOut)
def update_exam(exam_id: int, data: ExamUpdate, db: Session = Depends(get_db)):
    return _exam_admin_out(exam_service.update_exam(db, exam_service.get_exam(db, exam_id), data))


@router.delete("/exams/{exam_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_exam(exam_id: int, db: Session = Depends(get_db)):
    exam_service.delete_exam(db, exam_service.get_exam(db, exam_id))


@router.post("/exams/{exam_id}/questions", response_model=QuestionAdminOut, status_code=status.HTTP_201_CREATED)
def add_question(exam_id: int, data: QuestionCreate, db: Session = Depends(get_db)):
    return exam_service.add_question(db, exam_service.get_exam(db, exam_id), data)


def _question(db: Session, question_id: int) -> Question:
    question = db.get(Question, question_id)
    if question is None:
        raise NotFound("Question not found.")
    return question


@router.patch("/questions/{question_id}", response_model=QuestionAdminOut)
def update_question(question_id: int, data: QuestionUpdate, db: Session = Depends(get_db)):
    return exam_service.update_question(db, _question(db, question_id), data)


@router.delete("/questions/{question_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_question(question_id: int, db: Session = Depends(get_db)):
    exam_service.delete_question(db, _question(db, question_id))


# ------------------------------------------------------------------ sessions
@router.get("/sessions", response_model=list[SessionSummary])
def list_sessions(exam_id: int | None = None, session_status: SessionStatus | None = Query(None, alias="status"),
                  db: Session = Depends(get_db)):
    return report_service.session_summaries(db, exam_id=exam_id, status=session_status)


@router.get("/sessions/{session_id}/timeline")
def session_timeline(session_id: int, db: Session = Depends(get_db)):
    return report_service.session_timeline(db, session_id)


@router.post("/sessions/{session_id}/terminate", response_model=SessionSummary)
def terminate_session(session_id: int, data: TerminateRequest, db: Session = Depends(get_db),
                      admin: AdminUser = Depends(get_current_admin)):
    """End a session early. Intended for use after a human has reviewed the evidence."""
    session = db.get(ExamSession, session_id)
    if session is None:
        raise NotFound("Session not found.")
    if session.status != SessionStatus.IN_PROGRESS:
        raise Conflict("Only sessions in progress can be terminated.")
    exam_service.finalize_session(db, session, SessionStatus.TERMINATED, reason=data.reason)
    audit.info("admin=%s terminated session=%s reason=%r", admin.id, session_id, data.reason)
    return report_service.session_summaries(db, student_id=session.student_id, exam_id=session.exam_id)[0]


@router.get("/monitoring/live", response_model=list[LiveSession])
def live_monitoring(db: Session = Depends(get_db)):
    snapshot = live_registry.snapshot()
    sessions = db.scalars(select(ExamSession).where(ExamSession.status == SessionStatus.IN_PROGRESS)).all()
    out = []
    for session in sessions:
        if exam_service.expire_if_needed(db, session):
            continue
        state = snapshot.get(session.id)
        out.append(LiveSession(
            session_id=session.id, student_name=session.student.full_name,
            student_number=session.student.student_number, exam_title=session.exam.title,
            connected=bool(state and state.connected), last_frame_at=state.last_frame_at if state else session.last_frame_at,
            remaining_seconds=exam_service.remaining_seconds(session),
            face_count=state.face_count if state else None, status_level=state.status_level if state else None,
            status_messages=state.status_messages if state else [], event_count=len(session.events),
        ))
    return out


# -------------------------------------------------------------------- events
@router.get("/events", response_model=EventPage)
def list_events(exam_id: int | None = None, student_id: int | None = None, session_id: int | None = None,
                event_type: EventType | None = None, severity: Severity | None = None,
                review_status: ReviewStatus | None = None, limit: int = Query(50, ge=1, le=500),
                offset: int = Query(0, ge=0), db: Session = Depends(get_db)):
    return report_service.list_events(db, limit=limit, offset=offset, exam_id=exam_id, student_id=student_id,
                                      session_id=session_id, event_type=event_type, severity=severity,
                                      review_status=review_status)


@router.patch("/events/{event_id}/review", response_model=EventOut)
def review_event(event_id: int, data: EventReview, db: Session = Depends(get_db),
                 admin: AdminUser = Depends(get_current_admin)):
    event = report_service.review_event(db, event_id, admin, data)
    audit.info("admin=%s reviewed event=%s status=%s", admin.id, event_id, data.review_status.value)
    return report_service.event_out(event)


@router.get("/events/{event_id}/evidence", response_class=Response)
def event_evidence(event_id: int, db: Session = Depends(get_db), admin: AdminUser = Depends(get_current_admin)):
    event = report_service.get_event(db, event_id)
    if not event.evidence_path:
        raise NotFound("No evidence is stored for this event.")
    image = read_evidence(event.evidence_path)
    audit.info("admin=%s viewed evidence of event=%s", admin.id, event_id)
    return Response(content=image, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


# --------------------------------------------------------------- maintenance
@router.post("/maintenance/retention", response_model=RetentionResult)
def run_retention(db: Session = Depends(get_db), admin: AdminUser = Depends(get_current_admin)):
    result = retention_service.apply_retention_policy(db)
    audit.info("admin=%s ran retention: %s", admin.id, result.model_dump())
    return result
