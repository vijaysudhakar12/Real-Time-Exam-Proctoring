"""Exam lifecycle: availability, sessions, timing, answers, auto-submission and grading."""
from __future__ import annotations

from datetime import timedelta

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.schemas.exam import ExamCreate, ExamForStudent, ExamOut, ExamUpdate, QuestionCreate, QuestionUpdate
from backend.schemas.session import ResultOut, SessionOut
from backend.services.errors import BadRequest, Conflict, Forbidden, NotFound
from src.database.models import (
    FINISHED_STATUSES,
    AdminUser,
    Exam,
    ExamResult,
    ExamSession,
    Question,
    QuestionType,
    SessionStatus,
    Student,
    StudentAnswer,
)
from src.detection.types import VerificationResult
from src.proctoring.events import ReviewStatus
from src.proctoring.risk_scoring import EventSummary, heuristic_risk
from src.utils.time import utcnow

IDENTITY_VERIFICATION_VALID_MINUTES = 15


# ------------------------------------------------------------------ exams
def exam_totals(exam: Exam) -> tuple[int, float]:
    return len(exam.questions), float(sum(q.marks for q in exam.questions))


def exam_out(exam: Exam, cls=ExamOut, **extra):
    count, total = exam_totals(exam)
    data = ExamOut.model_validate(exam).model_dump()
    data.update(question_count=count, total_marks=total, **extra)
    return cls(**data)


def is_available(exam: Exam, now=None) -> bool:
    now = now or utcnow()
    if not exam.is_published:
        return False
    if exam.available_from and now < exam.available_from:
        return False
    if exam.available_until and now > exam.available_until:
        return False
    return True


def create_exam(db: Session, data: ExamCreate, admin: AdminUser) -> Exam:
    exam = Exam(**data.model_dump(), created_by_id=admin.id)
    db.add(exam)
    db.commit()
    db.refresh(exam)
    return exam


def update_exam(db: Session, exam: Exam, data: ExamUpdate) -> Exam:
    changes = data.model_dump(exclude_unset=True)
    if changes.get("is_published") and not exam.questions:
        raise BadRequest("Add at least one question before publishing.")
    if "duration_minutes" in changes and any(s.status != SessionStatus.NOT_STARTED for s in exam.sessions):
        raise Conflict("Duration cannot change after students have started this exam.")
    for key, value in changes.items():
        setattr(exam, key, value)
    if exam.available_from and exam.available_until and exam.available_from >= exam.available_until:
        raise BadRequest("available_from must be before available_until.")
    db.commit()
    db.refresh(exam)
    return exam


def get_exam(db: Session, exam_id: int) -> Exam:
    exam = db.get(Exam, exam_id)
    if exam is None:
        raise NotFound("Exam not found.")
    return exam


def _ensure_editable(exam: Exam) -> None:
    if any(s.status != SessionStatus.NOT_STARTED for s in exam.sessions):
        raise Conflict("Questions cannot change after students have started this exam.")


def add_question(db: Session, exam: Exam, data: QuestionCreate) -> Question:
    _ensure_editable(exam)
    position = data.position if data.position is not None else (max((q.position for q in exam.questions), default=-1) + 1)
    question = Question(exam_id=exam.id, position=position, question_type=data.question_type, text=data.text,
                        options=data.options, correct_answer=data.correct_answer, marks=data.marks)
    db.add(question)
    db.commit()
    db.refresh(question)
    db.refresh(exam)
    return question


def update_question(db: Session, question: Question, data: QuestionUpdate) -> Question:
    _ensure_editable(question.exam)
    try:
        merged = _merged_question(question, data)
    except ValidationError as exc:
        raise BadRequest(exc.errors()[0].get("msg", "Invalid question.")) from exc
    question.text, question.options = merged.text, merged.options
    question.correct_answer, question.marks, question.position = merged.correct_answer, merged.marks, merged.position
    db.commit()
    db.refresh(question)
    return question


def _merged_question(question: Question, data: QuestionUpdate) -> QuestionCreate:
    return QuestionCreate(
        question_type=question.question_type,
        text=data.text if data.text is not None else question.text,
        options=data.options if data.options is not None else question.options,
        correct_answer=data.correct_answer if data.correct_answer is not None else question.correct_answer,
        marks=data.marks if data.marks is not None else question.marks,
        position=data.position if data.position is not None else question.position,
    )  # re-validates the combination


def delete_question(db: Session, question: Question) -> None:
    _ensure_editable(question.exam)
    exam = question.exam
    db.delete(question)
    db.flush()
    if exam.is_published and not [q for q in exam.questions if q.id != question.id]:
        exam.is_published = False
    db.commit()


def delete_exam(db: Session, exam: Exam) -> None:
    if exam.sessions:
        raise Conflict("This exam has student sessions. Unpublish it instead of deleting it.")
    db.delete(exam)
    db.commit()


# --------------------------------------------------------------- sessions
def remaining_seconds(session: ExamSession, now=None) -> int | None:
    if session.status != SessionStatus.IN_PROGRESS or session.deadline_at is None:
        return None
    now = now or utcnow()
    return max(0, int((session.deadline_at - now).total_seconds()))


def session_out(session: ExamSession) -> SessionOut:
    return SessionOut(
        id=session.id,
        exam_id=session.exam_id,
        exam_title=session.exam.title,
        status=session.status,
        monitoring_consent_at=session.monitoring_consent_at,
        identity_verified_at=session.identity_verified_at,
        started_at=session.started_at,
        deadline_at=session.deadline_at,
        submitted_at=session.submitted_at,
        remaining_seconds=remaining_seconds(session),
        duration_minutes=session.exam.duration_minutes,
    )


def list_exams_for_student(db: Session, student: Student) -> list[ExamForStudent]:
    exams = db.scalars(select(Exam).where(Exam.is_published.is_(True)).order_by(Exam.created_at.desc())).all()
    sessions = {s.exam_id: s for s in student.sessions}
    items = []
    for exam in exams:
        session = sessions.get(exam.id)
        if not is_available(exam) and session is None:
            continue
        items.append(exam_out(exam, ExamForStudent, session_id=session.id if session else None,
                              session_status=session.status if session else None))
    return items


def get_student_exam(db: Session, exam_id: int) -> Exam:
    exam = db.get(Exam, exam_id)
    if exam is None or not exam.is_published:
        raise NotFound("Exam not found.")
    return exam


def get_or_create_session(db: Session, student: Student, exam_id: int, consent: bool) -> ExamSession:
    exam = get_student_exam(db, exam_id)
    session = db.scalar(select(ExamSession).where(ExamSession.student_id == student.id,
                                                  ExamSession.exam_id == exam_id))
    if session is not None:
        if not consent and session.status == SessionStatus.NOT_STARTED:
            raise BadRequest("Webcam monitoring consent is required to take this exam.")
        if consent and session.monitoring_consent_at is None:
            session.monitoring_consent_at = utcnow()
            db.commit()
        return session
    if not consent:
        raise BadRequest("Webcam monitoring consent is required to take this exam.")
    if not is_available(exam):
        raise Conflict("This exam is not open right now.")
    if not exam.questions:
        raise Conflict("This exam has no questions yet.")
    session = ExamSession(student_id=student.id, exam_id=exam.id, monitoring_consent_at=utcnow())
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def get_owned_session(db: Session, student: Student, session_id: int) -> ExamSession:
    session = db.get(ExamSession, session_id)
    if session is None or session.student_id != student.id:
        raise NotFound("Exam session not found.")
    expire_if_needed(db, session)
    return session


def record_identity_verification(db: Session, session: ExamSession, result: VerificationResult) -> None:
    session.identity_distance = result.distance
    session.identity_verified_at = utcnow() if result.verified else None
    db.commit()


def start_session(db: Session, session: ExamSession) -> ExamSession:
    if session.status == SessionStatus.IN_PROGRESS:
        return session
    if session.status in FINISHED_STATUSES:
        raise Conflict("This exam has already been submitted.")
    if session.monitoring_consent_at is None:
        raise BadRequest("Webcam monitoring consent is required.")
    now = utcnow()
    if session.identity_verified_at is None or now - session.identity_verified_at > timedelta(
        minutes=IDENTITY_VERIFICATION_VALID_MINUTES
    ):
        raise Forbidden("Verify your identity with the camera before starting.")
    exam = session.exam
    if not is_available(exam, now):
        raise Conflict("This exam is not open right now.")
    deadline = now + timedelta(minutes=exam.duration_minutes)
    if exam.available_until and exam.available_until < deadline:
        deadline = exam.available_until
    session.status = SessionStatus.IN_PROGRESS
    session.started_at = now
    session.deadline_at = deadline
    db.commit()
    db.refresh(session)
    return session


def expire_if_needed(db: Session, session: ExamSession) -> bool:
    if session.status == SessionStatus.IN_PROGRESS and session.deadline_at and utcnow() >= session.deadline_at:
        finalize_session(db, session, SessionStatus.AUTO_SUBMITTED)
        return True
    return False


def session_questions(session: ExamSession) -> tuple[list[Question], dict[int, str]]:
    if session.status != SessionStatus.IN_PROGRESS:
        raise Conflict("The exam is not in progress.")
    answers = {a.question_id: a.answer_text for a in session.answers}
    return list(session.exam.questions), answers


def save_answer(db: Session, session: ExamSession, question_id: int, answer: str) -> StudentAnswer:
    if session.status != SessionStatus.IN_PROGRESS:
        raise Conflict("Time is up or the exam was already submitted; answers can no longer change.")
    question = db.get(Question, question_id)
    if question is None or question.exam_id != session.exam_id:
        raise NotFound("Question not found in this exam.")
    answer = answer.strip()
    if answer and question.options and answer not in question.options:
        raise BadRequest("Choose one of the listed options.")
    record = db.scalar(select(StudentAnswer).where(StudentAnswer.session_id == session.id,
                                                   StudentAnswer.question_id == question_id))
    if record is None:
        record = StudentAnswer(session_id=session.id, question_id=question_id, answer_text=answer)
        db.add(record)
    else:
        record.answer_text = answer
        record.updated_at = utcnow()
    db.commit()
    db.refresh(record)
    return record


# ---------------------------------------------------------------- grading
def _normalise(text: str | None) -> str:
    return " ".join((text or "").split()).casefold()


def grade_session(session: ExamSession) -> tuple[float, float, bool]:
    answers = {a.question_id: a for a in session.answers}
    score, max_score, manual = 0.0, 0.0, False
    for question in session.exam.questions:
        max_score += question.marks
        record = answers.get(question.id)
        given = record.answer_text if record else ""
        if question.question_type == QuestionType.SHORT_ANSWER and not question.correct_answer:
            manual = True
            correct = None
        else:
            correct = bool(given) and _normalise(given) == _normalise(question.correct_answer)
        if record is not None:
            record.is_correct = correct
            record.marks_awarded = question.marks if correct else 0.0
        if correct:
            score += question.marks
    return score, max_score, manual


def finalize_session(db: Session, session: ExamSession, status: SessionStatus,
                     reason: str | None = None) -> ExamResult:
    if session.status in FINISHED_STATUSES and session.result is not None:
        return session.result
    now = utcnow()
    session.status = status
    session.submitted_at = min(now, session.deadline_at) if session.deadline_at else now
    session.termination_reason = reason
    score, max_score, manual = grade_session(session)
    percentage = round(100.0 * score / max_score, 2) if max_score else 0.0
    summaries = [
        EventSummary(e.event_type, e.severity, e.duration_seconds, e.review_status == ReviewStatus.DISMISSED)
        for e in session.events
    ]
    result = ExamResult(
        session_id=session.id,
        score=score,
        max_score=max_score,
        percentage=percentage,
        passed=percentage >= session.exam.pass_percentage,
        needs_manual_grading=manual,
        flagged_event_count=len(session.events),
        risk_score=heuristic_risk(summaries),
    )
    session.result = result
    db.commit()
    db.refresh(session)
    return result


def submit_session(db: Session, session: ExamSession) -> ExamSession:
    if session.status == SessionStatus.NOT_STARTED:
        raise Conflict("The exam has not been started.")
    if session.status == SessionStatus.IN_PROGRESS:
        finalize_session(db, session, SessionStatus.SUBMITTED)
    return session


def result_out(session: ExamSession) -> ResultOut | None:
    return ResultOut.model_validate(session.result) if session.result else None


def auto_submit_expired(db: Session) -> int:
    now = utcnow()
    expired = db.scalars(select(ExamSession).where(ExamSession.status == SessionStatus.IN_PROGRESS,
                                                   ExamSession.deadline_at <= now)).all()
    for session in expired:
        finalize_session(db, session, SessionStatus.AUTO_SUBMITTED)
    return len(expired)
