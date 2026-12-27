"""End-to-end API tests with an in-memory database and fake ML models."""
from __future__ import annotations

import base64
from datetime import timedelta

import pytest

pytestmark = pytest.mark.api

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from backend.main import create_app  # noqa: E402
from backend.services import face_service  # noqa: E402
from src.database.base import Base  # noqa: E402
from src.database.models import AdminUser, ExamSession, ProctoringEvent  # noqa: E402
from src.authentication.passwords import hash_password  # noqa: E402
from src.proctoring import model_registry  # noqa: E402
from src.proctoring.analyzer import FrameAnalyzer  # noqa: E402
from src.proctoring.rules import RuleConfig  # noqa: E402
from src.utils.time import utcnow  # noqa: E402
from tests.fakes import FakeFaceDetector, FakeHeadPose, FakeObjects, FakeRecognizer, jpeg_bytes  # noqa: E402

PASSWORD = "Correct-horse-42"


@pytest.fixture()
def factory():
    from sqlalchemy import create_engine, event

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    from src.database import models  # noqa: F401

    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@pytest.fixture()
def client(factory, monkeypatch):
    from backend.services.proctoring_service import live_registry

    monkeypatch.setattr(face_service, "get_face_recognizer", lambda: FakeRecognizer())
    live_registry._states.clear()
    app = create_app(session_factory=factory, run_background_tasks=False)
    with TestClient(app) as test_client:
        yield test_client


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def register_and_login(client, n: int = 1) -> str:
    email = f"student{n}@uni.test"
    r = client.post("/api/v1/auth/students/register", json={
        "student_number": f"S{n:05d}", "full_name": f"Student {n}", "email": email, "password": PASSWORD})
    assert r.status_code == 201, r.text
    r = client.post("/api/v1/auth/students/login", json={"email": email, "password": PASSWORD})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def admin_token(client, factory) -> str:
    with factory() as db:
        if not db.query(AdminUser).filter_by(username="admin").first():
            db.add(AdminUser(username="admin", email="admin@uni.test", full_name="Admin",
                             hashed_password=hash_password(PASSWORD), is_superuser=True))
            db.commit()
    r = client.post("/api/v1/auth/admin/login", json={"username": "admin", "password": PASSWORD})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def create_exam(client, admin: str, duration: int = 30) -> int:
    r = client.post("/api/v1/admin/exams", headers=auth(admin), json={
        "title": "Algorithms", "duration_minutes": duration, "pass_percentage": 50})
    assert r.status_code == 201, r.text
    exam_id = r.json()["id"]
    questions = [
        {"question_type": "MULTIPLE_CHOICE", "text": "2+2?", "options": ["3", "4"], "correct_answer": "4", "marks": 2},
        {"question_type": "TRUE_FALSE", "text": "Sky is green", "correct_answer": "False"},
        {"question_type": "SHORT_ANSWER", "text": "Keyword for unique rows", "correct_answer": "DISTINCT"},
    ]
    for q in questions:
        assert client.post(f"/api/v1/admin/exams/{exam_id}/questions", headers=auth(admin), json=q).status_code == 201
    assert client.patch(f"/api/v1/admin/exams/{exam_id}", headers=auth(admin),
                        json={"is_published": True}).status_code == 200
    return exam_id


def register_face(client, token: str) -> None:
    assert client.post("/api/v1/students/me/consent", headers=auth(token),
                       json={"biometric_consent": True}).status_code == 200
    files = [("files", (f"f{i}.jpg", jpeg_bytes(200), "image/jpeg")) for i in range(2)]
    r = client.post("/api/v1/students/me/face", headers=auth(token), files=files)
    assert r.status_code == 201, r.text


def start_exam(client, token: str, exam_id: int) -> int:
    r = client.post(f"/api/v1/exams/{exam_id}/sessions", headers=auth(token), json={"monitoring_consent": True})
    assert r.status_code == 200, r.text
    session_id = r.json()["id"]
    r = client.post(f"/api/v1/sessions/{session_id}/verify-face", headers=auth(token),
                    files={"file": ("me.jpg", jpeg_bytes(200), "image/jpeg")})
    assert r.status_code == 200 and r.json()["verified"], r.text
    r = client.post(f"/api/v1/sessions/{session_id}/start", headers=auth(token))
    assert r.status_code == 200 and r.json()["status"] == "IN_PROGRESS", r.text
    return session_id


# ------------------------------------------------------------------ auth
def test_registration_validation_and_duplicates(client):
    r = client.post("/api/v1/auth/students/register", json={
        "student_number": "S1", "full_name": "A", "email": "bad", "password": "short"})
    assert r.status_code == 422
    register_and_login(client, 1)
    r = client.post("/api/v1/auth/students/register", json={
        "student_number": "S99999", "full_name": "Copy", "email": "student1@uni.test", "password": PASSWORD})
    assert r.status_code == 409


def test_wrong_password_and_lockout(client):
    register_and_login(client, 2)
    for _ in range(5):
        r = client.post("/api/v1/auth/students/login", json={"email": "student2@uni.test", "password": "Wrong-pass-1"})
        assert r.status_code == 401
    r = client.post("/api/v1/auth/students/login", json={"email": "student2@uni.test", "password": PASSWORD})
    assert r.status_code == 429


def test_endpoints_require_auth_and_role(client, factory):
    assert client.get("/api/v1/students/me").status_code == 401
    student = register_and_login(client, 3)
    assert client.get("/api/v1/students/me", headers=auth(student)).status_code == 200
    assert client.get("/api/v1/admin/dashboard/stats", headers=auth(student)).status_code == 403
    admin = admin_token(client, factory)
    assert client.get("/api/v1/students/me", headers=auth(admin)).status_code == 403
    assert client.get("/api/v1/admin/dashboard/stats", headers=auth(admin)).status_code == 200
    assert client.get("/api/v1/students/me", headers=auth("garbage")).status_code == 401


# ------------------------------------------------------------- biometrics
def test_face_registration_requires_consent_and_is_encrypted(client, factory):
    token = register_and_login(client, 4)
    files = [("files", ("f.jpg", jpeg_bytes(), "image/jpeg"))]
    assert client.post("/api/v1/students/me/face", headers=auth(token), files=files).status_code == 409
    register_face(client, token)
    with factory() as db:
        from src.database.models import FaceProfile

        profile = db.query(FaceProfile).one()
        assert profile.encrypted_embedding.startswith(b"gAAAA")  # Fernet token, not raw floats
    assert client.get("/api/v1/students/me/face", headers=auth(token)).json()["registered"]
    # Withdrawing consent deletes the profile.
    client.post("/api/v1/students/me/consent", headers=auth(token), json={"biometric_consent": False})
    assert not client.get("/api/v1/students/me/face", headers=auth(token)).json()["registered"]


def test_face_upload_rejects_non_images(client):
    token = register_and_login(client, 5)
    client.post("/api/v1/students/me/consent", headers=auth(token), json={"biometric_consent": True})
    r = client.post("/api/v1/students/me/face", headers=auth(token),
                    files=[("files", ("x.jpg", b"not an image", "image/jpeg"))])
    assert r.status_code == 422
    r = client.post("/api/v1/students/me/face", headers=auth(token),
                    files=[("files", ("x.gif", b"GIF89a", "image/gif"))])
    assert r.status_code == 415


# ------------------------------------------------------------------ exams
def test_full_exam_flow_and_grading(client, factory):
    admin = admin_token(client, factory)
    exam_id = create_exam(client, admin)
    token = register_and_login(client, 6)

    # Consent is mandatory.
    r = client.post(f"/api/v1/exams/{exam_id}/sessions", headers=auth(token), json={"monitoring_consent": False})
    assert r.status_code == 400

    register_face(client, token)
    r = client.post(f"/api/v1/exams/{exam_id}/sessions", headers=auth(token), json={"monitoring_consent": True})
    session_id = r.json()["id"]
    # Cannot start before identity verification.
    assert client.post(f"/api/v1/sessions/{session_id}/start", headers=auth(token)).status_code == 403
    # Impostor photo (dark image) does not verify.
    r = client.post(f"/api/v1/sessions/{session_id}/verify-face", headers=auth(token),
                    files={"file": ("x.jpg", jpeg_bytes(20), "image/jpeg")})
    assert r.status_code == 200 and not r.json()["verified"]
    session_id = start_exam(client, token, exam_id)

    data = client.get(f"/api/v1/sessions/{session_id}/questions", headers=auth(token)).json()
    assert all("correct_answer" not in q for q in data["questions"])
    q = {item["text"]: item["id"] for item in data["questions"]}
    put = lambda qid, ans: client.put(f"/api/v1/sessions/{session_id}/answers/{qid}",  # noqa: E731
                                      headers=auth(token), json={"answer": ans})
    assert put(q["2+2?"], "5").status_code == 400  # not an option
    assert put(q["2+2?"], "4").status_code == 200
    assert put(q["Sky is green"], "True").status_code == 200
    assert put(q["Keyword for unique rows"], "  distinct ").status_code == 200

    r = client.post(f"/api/v1/sessions/{session_id}/submit", headers=auth(token))
    result = r.json()["result"]
    assert result["score"] == 3 and result["max_score"] == 4 and result["passed"]
    assert put(q["2+2?"], "3").status_code == 409  # locked after submission

    other = register_and_login(client, 7)
    assert client.get(f"/api/v1/sessions/{session_id}", headers=auth(other)).status_code == 404


def test_expired_session_is_auto_submitted(client, factory):
    admin = admin_token(client, factory)
    exam_id = create_exam(client, admin, duration=1)
    token = register_and_login(client, 8)
    register_face(client, token)
    session_id = start_exam(client, token, exam_id)
    with factory() as db:
        session = db.get(ExamSession, session_id)
        session.deadline_at = utcnow() - timedelta(seconds=1)
        db.commit()
    r = client.get(f"/api/v1/sessions/{session_id}", headers=auth(token))
    assert r.json()["status"] == "AUTO_SUBMITTED"
    assert client.get(f"/api/v1/sessions/{session_id}/questions", headers=auth(token)).status_code == 409


def test_questions_locked_once_started(client, factory):
    admin = admin_token(client, factory)
    exam_id = create_exam(client, admin)
    token = register_and_login(client, 9)
    register_face(client, token)
    start_exam(client, token, exam_id)
    r = client.post(f"/api/v1/admin/exams/{exam_id}/questions", headers=auth(admin), json={
        "question_type": "TRUE_FALSE", "text": "late", "correct_answer": "True"})
    assert r.status_code == 409
    assert client.delete(f"/api/v1/admin/exams/{exam_id}", headers=auth(admin)).status_code == 409


# -------------------------------------------------------------- proctoring
def frame_b64(value: int = 200) -> str:
    return base64.b64encode(jpeg_bytes(value)).decode()


def test_websocket_proctoring_events_review_and_reports(client, factory, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "MAX_FRAMES_PER_SECOND", 1000.0)
    monkeypatch.setattr(model_registry, "build_analyzer", lambda: FrameAnalyzer(
        FakeFaceDetector(2), FakeHeadPose(), FakeObjects(["cell phone"]), FakeRecognizer()))
    monkeypatch.setattr(model_registry, "rule_config_from_settings", lambda: RuleConfig(
        multiple_faces_seconds=0, object_min_hits=1, object_window_frames=1, cooldown_seconds=0))

    admin = admin_token(client, factory)
    exam_id = create_exam(client, admin)
    token = register_and_login(client, 10)
    register_face(client, token)
    session_id = start_exam(client, token, exam_id)

    with pytest.raises(Exception):
        with client.websocket_connect(f"/api/v1/ws/proctoring/{session_id}?token=bad") as ws:
            ws.receive_json()

    with client.websocket_connect(f"/api/v1/ws/proctoring/{session_id}?token={token}") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "frame", "image": "not-an-image"})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "frame", "image": frame_b64()})
        message = ws.receive_json()
        assert message["type"] == "analysis"
        assert message["analysis"]["face_count"] == 2
        assert message["status"]["level"] == "WARNING"
        kinds = {e["event_type"] for e in message["events"]}
        assert kinds == {"MULTIPLE_FACES", "PHONE_DETECTED"}
        live = client.get("/api/v1/admin/monitoring/live", headers=auth(admin)).json()
        assert live[0]["connected"] and live[0]["face_count"] == 2

    events = client.get("/api/v1/admin/events", headers=auth(admin), params={"review_status": "PENDING"}).json()
    assert events["total"] == 2
    event = events["items"][0]
    assert event["has_evidence"]

    # Evidence: admins only, decrypted on the fly.
    assert client.get(f"/api/v1/admin/events/{event['id']}/evidence", headers=auth(token)).status_code == 403
    r = client.get(f"/api/v1/admin/events/{event['id']}/evidence", headers=auth(admin))
    assert r.status_code == 200 and r.content.startswith(b"\xff\xd8")
    with factory() as db:
        stored = db.get(ProctoringEvent, event["id"])
        from config import settings as s

        raw = (s.EVIDENCE_DIR / stored.evidence_path).read_bytes()
        assert not raw.startswith(b"\xff\xd8")  # encrypted at rest

    r = client.patch(f"/api/v1/admin/events/{event['id']}/review", headers=auth(admin),
                     json={"review_status": "DISMISSED", "notes": "Reflection in window"})
    assert r.json()["review_status"] == "DISMISSED" and r.json()["reviewed_by_id"]

    timeline = client.get(f"/api/v1/admin/sessions/{session_id}/timeline", headers=auth(admin)).json()
    assert any(item["kind"] == "event" for item in timeline["timeline"])

    csv = client.get("/api/v1/admin/reports/events.csv", headers=auth(admin))
    assert csv.status_code == 200 and "MULTIPLE_FACES" in csv.text
    csv = client.get(f"/api/v1/admin/reports/exams/{exam_id}/sessions.csv", headers=auth(admin))
    assert "Student 10" in csv.text
    stats = client.get("/api/v1/admin/dashboard/stats", headers=auth(admin)).json()
    assert stats["active_sessions"] == 1 and stats["events_by_type"]["PHONE_DETECTED"] == 1


def test_websocket_rejects_other_students_and_finished_sessions(client, factory, monkeypatch):
    monkeypatch.setattr(model_registry, "build_analyzer", lambda: FrameAnalyzer(FakeFaceDetector(1)))
    admin = admin_token(client, factory)
    exam_id = create_exam(client, admin)
    owner = register_and_login(client, 11)
    register_face(client, owner)
    session_id = start_exam(client, owner, exam_id)
    intruder = register_and_login(client, 12)
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(f"/api/v1/ws/proctoring/{session_id}?token={intruder}") as ws:
            ws.receive_json()
    assert exc.value.code == 4403
    client.post(f"/api/v1/sessions/{session_id}/submit", headers=auth(owner))
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(f"/api/v1/ws/proctoring/{session_id}?token={owner}") as ws:
            ws.receive_json()
    assert exc.value.code == 4409


def test_admin_can_erase_student(client, factory):
    admin = admin_token(client, factory)
    token = register_and_login(client, 13)
    register_face(client, token)
    me = client.get("/api/v1/students/me", headers=auth(token)).json()
    assert client.delete(f"/api/v1/admin/students/{me['id']}", headers=auth(admin)).status_code == 204
    assert client.get("/api/v1/students/me", headers=auth(token)).status_code == 401
