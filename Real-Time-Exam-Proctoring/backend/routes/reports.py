from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session

from backend.deps import get_current_admin, get_db
from backend.services import report_service
from src.proctoring.events import EventType, ReviewStatus, Severity

router = APIRouter(prefix="/admin/reports", tags=["reports"], dependencies=[Depends(get_current_admin)])


def _csv(content: str, name: str) -> Response:
    return Response(content=content, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}-{date.today()}.csv"',
                             "Cache-Control": "no-store"})


@router.get("/exams/{exam_id}")
def exam_report(exam_id: int, db: Session = Depends(get_db)):
    return report_service.exam_report(db, exam_id)


@router.get("/exams/{exam_id}/sessions.csv")
def exam_sessions_csv(exam_id: int, db: Session = Depends(get_db)):
    report_service.exam_report(db, exam_id)  # 404 if missing
    return _csv(report_service.sessions_csv(db, exam_id), f"exam-{exam_id}-sessions")


@router.get("/sessions.csv")
def all_sessions_csv(db: Session = Depends(get_db)):
    return _csv(report_service.sessions_csv(db), "all-sessions")


@router.get("/events.csv")
def events_csv(exam_id: int | None = None, student_id: int | None = None, event_type: EventType | None = None,
               severity: Severity | None = None, review_status: ReviewStatus | None = None,
               db: Session = Depends(get_db)):
    return _csv(report_service.events_csv(db, exam_id=exam_id, student_id=student_id, event_type=event_type,
                                          severity=severity, review_status=review_status), "proctoring-events")
