"""Real-time proctoring over WebSocket.

Protocol (JSON messages):
  client -> {"type": "frame", "image": "<base64 JPEG>"}   (or {"type": "ping"})
  server -> {"type": "ready", ...} once after connecting
            {"type": "analysis", "analysis": {...}, "status": {...}, "events": [...], "remaining_seconds": n}
            {"type": "throttled"} when frames arrive faster than MAX_FRAMES_PER_SECOND
            {"type": "error", "detail": "..."} for a bad frame (connection stays open)
            {"type": "session_ended", "status": "..."} when time is up or the exam was submitted
Authentication: pass the student's access token as the ``token`` query parameter.
Close codes: 4401 invalid token, 4403 not allowed, 4409 session not in progress, 1011 server error.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from backend.services import exam_service, face_service
from backend.services.proctoring_service import LiveState, live_registry, persist_events
from backend.deps import student_from_payload
from config import settings
from src.authentication.tokens import TokenError, decode_access_token
from src.database.models import ExamSession, SessionStatus
from src.proctoring import model_registry
from src.proctoring.monitor import ProctoringMonitor
from src.utils.image import ImageValidationError, decode_base64_image
from src.utils.time import utcnow

logger = logging.getLogger(__name__)
router = APIRouter(tags=["proctoring"])


@router.get("/proctoring/status")
def proctoring_status():
    """Which models are loaded or unavailable (no personal data)."""
    return model_registry.status()


def _open_session(factory, payload: dict, session_id: int):
    with factory() as db:
        student = student_from_payload(db, payload)
        session = db.get(ExamSession, session_id)
        if session is None or session.student_id != student.id:
            raise PermissionError("Session not found.")
        exam_service.expire_if_needed(db, session)
        if session.status != SessionStatus.IN_PROGRESS:
            raise LookupError("The exam is not in progress.")
        reference = face_service.load_reference_embedding(student.face_profile)
        state = LiveState(session_id=session.id, student_name=student.full_name,
                          student_number=student.student_number, exam_title=session.exam.title)
        return reference, state


@router.websocket("/ws/proctoring/{session_id}")
async def proctoring_socket(websocket: WebSocket, session_id: int, token: str = Query(...)):
    factory = websocket.app.state.session_factory
    try:
        payload = decode_access_token(token, settings.SECRET_KEY, settings.JWT_ALGORITHM)
        reference, state = await run_in_threadpool(_open_session, factory, payload, session_id)
    except TokenError:
        await websocket.close(code=4401, reason="Invalid token")
        return
    except (HTTPException, PermissionError):
        await websocket.close(code=4403, reason="Not allowed")
        return
    except LookupError:
        await websocket.close(code=4409, reason="Session not in progress")
        return

    await websocket.accept()
    try:
        analyzer = await run_in_threadpool(model_registry.build_analyzer)
    except RuntimeError as exc:
        await websocket.send_json({"type": "error", "detail": str(exc)})
        await websocket.close(code=1011)
        return

    monitor = ProctoringMonitor(
        analyzer,
        model_registry.rule_config_from_settings(),
        reference_embedding=reference,
        max_fps=settings.MAX_FRAMES_PER_SECOND,
        identity_interval_seconds=settings.IDENTITY_CHECK_INTERVAL_SECONDS,
    )
    live_registry.connect(state)
    await websocket.send_json({"type": "ready", "max_fps": settings.MAX_FRAMES_PER_SECOND,
                               "identity_checks": reference is not None, "models": model_registry.status()})

    def persist(events, frame, analysis_dict):
        with factory() as db:
            session = db.get(ExamSession, session_id)
            if session is None or exam_service.expire_if_needed(db, session) or \
                    session.status != SessionStatus.IN_PROGRESS:
                return None, session.status.value if session else "MISSING"
            session.last_frame_at = utcnow()
            db.commit()
            persist_events(db, session, events, frame, analysis_dict)
            return exam_service.remaining_seconds(session), None

    try:
        while True:
            message = await websocket.receive_json()
            kind = message.get("type") if isinstance(message, dict) else None
            if kind == "ping":
                await websocket.send_json({"type": "pong"})
                continue
            if kind != "frame":
                await websocket.send_json({"type": "error", "detail": "Unknown message type."})
                continue
            if not monitor.should_process():
                await websocket.send_json({"type": "throttled"})
                continue
            try:
                frame = decode_base64_image(message.get("image", ""), settings.MAX_UPLOAD_BYTES,
                                            settings.MAX_IMAGE_DIMENSION)
            except ImageValidationError as exc:
                await websocket.send_json({"type": "error", "detail": str(exc)})
                continue

            analysis, events, status = await run_in_threadpool(monitor.process, frame)
            analysis_dict = analysis.to_dict()
            remaining, ended_status = await run_in_threadpool(persist, events, frame, analysis_dict)
            if ended_status is not None:
                await websocket.send_json({"type": "session_ended", "status": ended_status})
                await websocket.close(code=1000)
                break
            live_registry.update(session_id, face_count=analysis.face_count, status=status, new_events=len(events))
            await websocket.send_json({
                "type": "analysis",
                "analysis": analysis_dict,
                "status": status,
                "events": [e.to_dict() for e in events],
                "remaining_seconds": remaining,
            })
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Proctoring stream failed for session %s", session_id)
        try:
            await websocket.close(code=1011)
        except RuntimeError:
            pass
    finally:
        live_registry.disconnect(session_id)
