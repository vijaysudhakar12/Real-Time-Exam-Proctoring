"""Live monitoring state, event persistence and encrypted evidence storage."""
from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from backend.services.errors import NotFound
from config import settings
from src.database.models import ExamSession, ProctoringEvent
from src.proctoring.events import DetectedEvent
from src.utils.crypto import DataCipher
from src.utils.drawing import draw_analysis, scale_analysis
from src.utils.image import encode_jpeg, resize_max_side
from src.utils.time import utcnow

logger = logging.getLogger(__name__)


# ------------------------------------------------------------ live registry
@dataclass
class LiveState:
    session_id: int
    student_name: str
    student_number: str
    exam_title: str
    connected: bool = True
    last_frame_at: datetime | None = None
    face_count: int | None = None
    status_level: str | None = None
    status_messages: list[str] = field(default_factory=list)
    event_count: int = 0


class LiveRegistry:
    """In-process view of connected proctoring streams for the admin live overview."""

    def __init__(self):
        self._states: dict[int, LiveState] = {}
        self._lock = threading.Lock()

    def connect(self, state: LiveState) -> None:
        with self._lock:
            previous = self._states.get(state.session_id)
            if previous:
                state.event_count = previous.event_count
            self._states[state.session_id] = state

    def update(self, session_id: int, *, face_count: int, status: dict, new_events: int) -> None:
        with self._lock:
            state = self._states.get(session_id)
            if state is None:
                return
            state.last_frame_at = utcnow()
            state.face_count = face_count
            state.status_level = status.get("level")
            state.status_messages = list(status.get("messages", []))
            state.event_count += new_events

    def disconnect(self, session_id: int) -> None:
        with self._lock:
            if session_id in self._states:
                self._states[session_id].connected = False

    def remove(self, session_id: int) -> None:
        with self._lock:
            self._states.pop(session_id, None)

    def snapshot(self) -> dict[int, LiveState]:
        with self._lock:
            return {k: LiveState(**vars(v)) for k, v in self._states.items()}


live_registry = LiveRegistry()


# ----------------------------------------------------------------- evidence
def _evidence_root() -> Path:
    root = Path(settings.EVIDENCE_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def save_evidence(frame: np.ndarray, analysis: dict, session_id: int) -> str:
    """Encrypt an annotated, downscaled snapshot and return its path relative to the evidence root."""
    small = resize_max_side(frame, 640)
    annotated = draw_analysis(small, scale_analysis(analysis, small.shape[1]) if analysis else {})
    token = DataCipher(settings.ENCRYPTION_KEY).encrypt_bytes(encode_jpeg(annotated, quality=80))
    folder = _evidence_root() / f"session_{session_id}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}.enc"
    path.write_bytes(token)
    return path.relative_to(_evidence_root()).as_posix()


def evidence_file(relative_path: str) -> Path:
    root = _evidence_root()
    path = (root / relative_path).resolve()
    if root not in path.parents:  # path traversal guard
        raise NotFound("Evidence not found.")
    return path


def read_evidence(relative_path: str) -> bytes:
    path = evidence_file(relative_path)
    if not path.is_file():
        raise NotFound("Evidence file has been deleted under the retention policy.")
    return DataCipher(settings.ENCRYPTION_KEY).decrypt_bytes(path.read_bytes())


def delete_evidence(relative_path: str | None) -> bool:
    if not relative_path:
        return False
    try:
        path = evidence_file(relative_path)
    except NotFound:
        return False
    if path.is_file():
        path.unlink()
        return True
    return False


# ------------------------------------------------------------------- events
def persist_events(
    db: Session,
    session: ExamSession,
    detected: list[DetectedEvent],
    frame: np.ndarray | None = None,
    analysis: dict | None = None,
) -> list[ProctoringEvent]:
    stored = []
    for event in detected:
        evidence_path = None
        if settings.SAVE_EVIDENCE and frame is not None:
            try:
                evidence_path = save_evidence(frame, analysis or {}, session.id)
            except Exception:
                logger.exception("Could not save evidence for session %s", session.id)
        record = ProctoringEvent(
            session_id=session.id,
            student_id=session.student_id,
            exam_id=session.exam_id,
            event_type=event.event_type,
            severity=event.severity,
            confidence=None if event.confidence is None else float(min(max(event.confidence, 0.0), 1.0)),
            duration_seconds=event.duration_seconds,
            occurred_at=(datetime.fromtimestamp(event.timestamp, timezone.utc).replace(tzinfo=None)
                         if event.timestamp else utcnow()),
            details=event.details,
            evidence_path=evidence_path,
        )
        db.add(record)
        stored.append(record)
    if stored:
        db.commit()
    return stored
