"""Data retention: delete expired evidence and events, and erase a student's data on request."""
from __future__ import annotations

from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.schemas.admin import RetentionResult
from backend.services.proctoring_service import delete_evidence, live_registry
from config import settings
from src.database.models import ProctoringEvent, Student
from src.utils.time import utcnow


def apply_retention_policy(db: Session) -> RetentionResult:
    now = utcnow()
    evidence_cutoff = now - timedelta(days=settings.EVIDENCE_RETENTION_DAYS)
    event_cutoff = now - timedelta(days=settings.EVENT_RETENTION_DAYS)

    files_deleted = 0
    old_evidence = db.scalars(select(ProctoringEvent).where(
        ProctoringEvent.occurred_at < evidence_cutoff, ProctoringEvent.evidence_path.is_not(None))).all()
    for event in old_evidence:
        files_deleted += delete_evidence(event.evidence_path)
        event.evidence_path = None

    old_events = db.scalars(select(ProctoringEvent).where(ProctoringEvent.occurred_at < event_cutoff)).all()
    for event in old_events:
        files_deleted += delete_evidence(event.evidence_path)
        db.delete(event)
    db.commit()
    return RetentionResult(evidence_files_deleted=files_deleted, events_deleted=len(old_events))


def erase_student(db: Session, student: Student) -> None:
    """Delete a student account with all biometric data, sessions, answers, events and evidence files."""
    for session in student.sessions:
        live_registry.remove(session.id)
        for event in session.events:
            delete_evidence(event.evidence_path)
    db.delete(student)
    db.commit()
