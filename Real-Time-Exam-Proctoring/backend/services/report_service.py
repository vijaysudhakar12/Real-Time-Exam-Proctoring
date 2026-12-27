"""Dashboard statistics, event review, timelines, risk ranking and CSV exports."""
from __future__ import annotations

from datetime import timedelta

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.schemas.admin import DashboardStats, SessionSummary
from backend.schemas.event import EventOut, EventPage, EventReview
from backend.services.errors import NotFound
from src.database.models import (
    FINISHED_STATUSES,
    AdminUser,
    Exam,
    ExamSession,
    FaceProfile,
    ProctoringEvent,
    SessionStatus,
    Student,
)
from src.proctoring.events import EventType, ReviewStatus, Severity
from src.proctoring.risk_scoring import EventSummary, LearnedRiskModel, heuristic_risk, session_features
from src.utils.time import utcnow


def _count(db: Session, stmt) -> int:
    return int(db.scalar(stmt) or 0)


def dashboard_stats(db: Session) -> DashboardStats:
    by_type = dict(db.execute(select(ProctoringEvent.event_type, func.count()).group_by(ProctoringEvent.event_type)).all())
    by_sev = dict(db.execute(select(ProctoringEvent.severity, func.count()).group_by(ProctoringEvent.severity)).all())
    by_review = dict(db.execute(
        select(ProctoringEvent.review_status, func.count()).group_by(ProctoringEvent.review_status)).all())
    since = utcnow() - timedelta(days=6)
    rows = db.execute(
        select(func.date(ProctoringEvent.occurred_at), func.count())
        .where(ProctoringEvent.occurred_at >= since.replace(hour=0, minute=0, second=0, microsecond=0))
        .group_by(func.date(ProctoringEvent.occurred_at))
    ).all()
    per_day = {(since + timedelta(days=i)).date().isoformat(): 0 for i in range(7)}
    for day, count in rows:
        per_day[str(day)] = count
    return DashboardStats(
        total_students=_count(db, select(func.count(Student.id))),
        active_students=_count(db, select(func.count(Student.id)).where(Student.is_active.is_(True))),
        students_with_face_profile=_count(db, select(func.count(FaceProfile.id))),
        total_exams=_count(db, select(func.count(Exam.id))),
        published_exams=_count(db, select(func.count(Exam.id)).where(Exam.is_published.is_(True))),
        active_sessions=_count(db, select(func.count(ExamSession.id)).where(
            ExamSession.status == SessionStatus.IN_PROGRESS)),
        completed_sessions=_count(db, select(func.count(ExamSession.id)).where(
            ExamSession.status.in_(FINISHED_STATUSES))),
        total_events=_count(db, select(func.count(ProctoringEvent.id))),
        pending_reviews=by_review.get(ReviewStatus.PENDING, 0),
        events_by_type={t.value: by_type.get(t, 0) for t in EventType},
        events_by_severity={s.value: by_sev.get(s, 0) for s in Severity},
        events_by_review_status={r.value: by_review.get(r, 0) for r in ReviewStatus},
        events_last_7_days=per_day,
    )


# ------------------------------------------------------------------- events
def event_out(event: ProctoringEvent) -> EventOut:
    out = EventOut.model_validate(event)
    out.has_evidence = bool(event.evidence_path)
    out.student_name = event.student.full_name if event.student else None
    out.student_number = event.student.student_number if event.student else None
    out.exam_title = event.session.exam.title if event.session else None
    return out


def _event_query(exam_id=None, student_id=None, session_id=None, event_type=None, severity=None, review_status=None):
    stmt = select(ProctoringEvent)
    for column, value in (
        (ProctoringEvent.exam_id, exam_id),
        (ProctoringEvent.student_id, student_id),
        (ProctoringEvent.session_id, session_id),
        (ProctoringEvent.event_type, event_type),
        (ProctoringEvent.severity, severity),
        (ProctoringEvent.review_status, review_status),
    ):
        if value is not None:
            stmt = stmt.where(column == value)
    return stmt


def list_events(db: Session, limit: int = 50, offset: int = 0, **filters) -> EventPage:
    stmt = _event_query(**filters)
    total = _count(db, select(func.count()).select_from(stmt.subquery()))
    rows = db.scalars(
        stmt.options(selectinload(ProctoringEvent.student), selectinload(ProctoringEvent.session))
        .order_by(ProctoringEvent.occurred_at.desc()).limit(limit).offset(offset)
    ).all()
    return EventPage(total=total, items=[event_out(e) for e in rows])


def get_event(db: Session, event_id: int) -> ProctoringEvent:
    event = db.get(ProctoringEvent, event_id)
    if event is None:
        raise NotFound("Event not found.")
    return event


def review_event(db: Session, event_id: int, admin: AdminUser, review: EventReview) -> ProctoringEvent:
    event = get_event(db, event_id)
    event.review_status = review.review_status
    event.review_notes = review.notes
    event.reviewed_by_id = admin.id if review.review_status != ReviewStatus.PENDING else None
    event.reviewed_at = utcnow() if review.review_status != ReviewStatus.PENDING else None
    db.commit()
    # Keep the stored risk score in step with review decisions.
    session = event.session
    if session.result is not None:
        session.result.risk_score = heuristic_risk(_summaries(session))
        db.commit()
    db.refresh(event)
    return event


# ----------------------------------------------------------------- sessions
def _summaries(session: ExamSession) -> list[EventSummary]:
    return [EventSummary(e.event_type, e.severity, e.duration_seconds, e.review_status == ReviewStatus.DISMISSED)
            for e in session.events]


def _risk_scores(db: Session, sessions: list[ExamSession]) -> dict[int, float]:
    """Heuristic by default; a model trained on reviewed sessions when enough labels exist."""
    scores = {s.id: heuristic_risk(_summaries(s)) for s in sessions}
    reviewed = db.scalars(
        select(ExamSession).options(selectinload(ExamSession.events)).where(ExamSession.events.any())
    ).all()
    labelled = [s for s in reviewed if s.events and all(e.review_status != ReviewStatus.PENDING for e in s.events)]
    if len(labelled) >= LearnedRiskModel.MIN_SAMPLES:
        model = LearnedRiskModel()
        features = [session_features(_summaries(s)) for s in labelled]
        labels = [int(any(e.review_status == ReviewStatus.CONFIRMED for e in s.events)) for s in labelled]
        if model.fit(features, labels):
            for s in sessions:
                scores[s.id] = round(float(model.predict(session_features(_summaries(s)))[0]), 1)
    return scores


def session_summaries(db: Session, exam_id: int | None = None, student_id: int | None = None,
                      status: SessionStatus | None = None) -> list[SessionSummary]:
    stmt = select(ExamSession).options(
        selectinload(ExamSession.student), selectinload(ExamSession.exam),
        selectinload(ExamSession.events), selectinload(ExamSession.result),
    ).order_by(ExamSession.created_at.desc())
    if exam_id is not None:
        stmt = stmt.where(ExamSession.exam_id == exam_id)
    if student_id is not None:
        stmt = stmt.where(ExamSession.student_id == student_id)
    if status is not None:
        stmt = stmt.where(ExamSession.status == status)
    sessions = db.scalars(stmt).all()
    risk = _risk_scores(db, sessions)
    out = []
    for s in sessions:
        out.append(SessionSummary(
            session_id=s.id, student_id=s.student_id, student_name=s.student.full_name,
            student_number=s.student.student_number, exam_id=s.exam_id, exam_title=s.exam.title,
            status=s.status.value, started_at=s.started_at, submitted_at=s.submitted_at, deadline_at=s.deadline_at,
            score=s.result.score if s.result else None, percentage=s.result.percentage if s.result else None,
            passed=s.result.passed if s.result else None, event_count=len(s.events),
            high_severity_count=sum(e.severity == Severity.HIGH for e in s.events),
            pending_review_count=sum(e.review_status == ReviewStatus.PENDING for e in s.events),
            risk_score=risk.get(s.id),
        ))
    return out


def session_timeline(db: Session, session_id: int) -> dict:
    session = db.get(ExamSession, session_id)
    if session is None:
        raise NotFound("Session not found.")
    summary = session_summaries(db, student_id=session.student_id, exam_id=session.exam_id)[0]
    items = []
    if session.created_at:
        items.append({"time": session.created_at, "kind": "session", "label": "Session created"})
    if session.identity_verified_at:
        items.append({"time": session.identity_verified_at, "kind": "session", "label": "Identity verified"})
    if session.started_at:
        items.append({"time": session.started_at, "kind": "session", "label": "Exam started"})
    for event in session.events:
        items.append({"time": event.occurred_at, "kind": "event", "label": event.event_type.value,
                      "severity": event.severity.value, "event_id": event.id,
                      "review_status": event.review_status.value})
    if session.submitted_at:
        items.append({"time": session.submitted_at, "kind": "session", "label": f"Exam {session.status.value.lower()}"})
    items.sort(key=lambda item: item["time"])
    return {"session": summary, "timeline": items, "events": [event_out(e) for e in session.events]}


def exam_report(db: Session, exam_id: int) -> dict:
    exam = db.get(Exam, exam_id)
    if exam is None:
        raise NotFound("Exam not found.")
    sessions = session_summaries(db, exam_id=exam_id)
    finished = [s for s in sessions if s.percentage is not None]
    events = db.scalars(select(ProctoringEvent).where(ProctoringEvent.exam_id == exam_id)).all()
    return {
        "exam_id": exam.id,
        "title": exam.title,
        "attempts": len(sessions),
        "completed": len(finished),
        "average_percentage": round(sum(s.percentage for s in finished) / len(finished), 2) if finished else None,
        "pass_rate": round(100 * sum(bool(s.passed) for s in finished) / len(finished), 1) if finished else None,
        "events_by_type": {t.value: sum(e.event_type == t for e in events) for t in EventType},
        "pending_reviews": sum(e.review_status == ReviewStatus.PENDING for e in events),
        "sessions": [s.model_dump() for s in sessions],
    }


# --------------------------------------------------------------------- CSV
def sessions_csv(db: Session, exam_id: int | None = None) -> str:
    rows = [s.model_dump() for s in session_summaries(db, exam_id=exam_id)]
    columns = list(SessionSummary.model_fields)
    return pd.DataFrame(rows, columns=columns).to_csv(index=False)


def events_csv(db: Session, **filters) -> str:
    events = db.scalars(_event_query(**filters).order_by(ProctoringEvent.occurred_at)).all()
    rows = []
    for e in events:
        out = event_out(e)
        rows.append({
            "event_id": out.id, "occurred_at": out.occurred_at, "exam_id": out.exam_id, "exam_title": out.exam_title,
            "session_id": out.session_id, "student_id": out.student_id, "student_number": out.student_number,
            "student_name": out.student_name, "event_type": out.event_type.value, "severity": out.severity.value,
            "confidence": out.confidence, "duration_seconds": out.duration_seconds,
            "review_status": out.review_status.value, "reviewed_at": out.reviewed_at, "review_notes": out.review_notes,
        })
    columns = ["event_id", "occurred_at", "exam_id", "exam_title", "session_id", "student_id", "student_number",
               "student_name", "event_type", "severity", "confidence", "duration_seconds", "review_status",
               "reviewed_at", "review_notes"]
    return pd.DataFrame(rows, columns=columns).to_csv(index=False)
