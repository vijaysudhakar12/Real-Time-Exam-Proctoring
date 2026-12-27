"""Student app: sign in, face registration, exams, history and privacy settings.

Run with:  streamlit run app/student_dashboard.py   (or `python main.py student`)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.api_client import ApiClient, ApiError  # noqa: E402
from app.exam_interface import render_exam  # noqa: E402
from app.ui import SESSION_STATUS_LABELS, camera_indicator, fmt_dt, setup_page  # noqa: E402

setup_page("Exams", "📝")

if "api" not in st.session_state:
    st.session_state["api"] = ApiClient()
api: ApiClient = st.session_state["api"]


def sign_out() -> None:
    stream = st.session_state.get("proctor_stream")
    if stream:
        stream.stop()
    st.session_state.clear()


def refresh_profile() -> dict:
    st.session_state["student"] = api.get("/students/me")
    return st.session_state["student"]


# ------------------------------------------------------------------ auth
def auth_page() -> None:
    st.title("Online exams")
    st.markdown('<p class="muted">Sign in to take your exams. Exams are monitored through your webcam.</p>',
                unsafe_allow_html=True)
    sign_in, register = st.tabs(["Sign in", "Create account"])
    with sign_in:
        with st.form("login"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", type="primary"):
                try:
                    token = api.post("/auth/students/login", json={"email": email, "password": password})
                    api.token = token["access_token"]
                    refresh_profile()
                    st.session_state["page"] = "exams"
                    st.rerun()
                except ApiError as exc:
                    st.error(exc.detail)
    with register:
        with st.form("register"):
            full_name = st.text_input("Full name")
            student_number = st.text_input("Student number")
            email = st.text_input("University email")
            password = st.text_input("Password", type="password",
                                     help="At least 10 characters, including a letter and a number.")
            confirm = st.text_input("Repeat password", type="password")
            if st.form_submit_button("Create account", type="primary"):
                if password != confirm:
                    st.error("Passwords don't match.")
                else:
                    try:
                        api.post("/auth/students/register", json={
                            "full_name": full_name, "student_number": student_number,
                            "email": email, "password": password})
                        st.success("Account created. Sign in with your email and password.")
                    except ApiError as exc:
                        st.error(exc.detail)


# ----------------------------------------------------------------- exams
def exams_page(student: dict) -> None:
    st.title("My exams")
    if not student["has_face_profile"]:
        st.info("Register your face before your first exam. It's used to confirm your identity.")
        if st.button("Register my face", type="primary"):
            st.session_state["page"] = "face"
            st.rerun()
    try:
        exams = api.get("/exams")
    except ApiError as exc:
        st.error(exc.detail)
        return
    if not exams:
        st.markdown("No exams are open for you right now. Exams appear here when your examiner publishes them.")
        return
    for exam in exams:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(f"### {exam['title']}")
                if exam["description"]:
                    st.markdown(exam["description"])
                st.markdown(
                    f'<p class="muted">{exam["duration_minutes"]} minutes, {exam["question_count"]} questions. '
                    f'{SESSION_STATUS_LABELS.get(exam["session_status"], "")}</p>', unsafe_allow_html=True)
            with right:
                finished = exam["session_status"] in ("SUBMITTED", "AUTO_SUBMITTED", "TERMINATED")
                label = {"IN_PROGRESS": "Resume", None: "Open"}.get(exam["session_status"], "Open")
                if finished:
                    label = "View result"
                if st.button(label, key=f"open_{exam['id']}", type="primary" if not finished else "secondary",
                             disabled=not student["has_face_profile"] and not finished,
                             use_container_width=True):
                    st.session_state["exam_id"] = exam["id"]
                    st.session_state["page"] = "exam"
                    st.session_state.pop("session", None)
                    st.rerun()


# ------------------------------------------------------------------ face
def face_page(student: dict) -> None:
    st.title("Face registration")
    st.markdown(
        "Your face profile lets the system confirm it's really you at the start of and during each exam. "
        "We store an encrypted numerical template derived from your photos, not the photos themselves. "
        "You can delete it at any time under Privacy."
    )
    if not student["biometric_consent_at"]:
        with st.container(border=True):
            agree = st.checkbox("I consent to my face being processed to verify my identity during exams.")
            if st.button("Save consent", type="primary", disabled=not agree):
                api.post("/students/me/consent", json={"biometric_consent": True})
                refresh_profile()
                st.rerun()
        return

    status = api.get("/students/me/face")
    if status["registered"]:
        st.success(f"Face profile registered on {fmt_dt(status['updated_at'])}. Retake it if your appearance has "
                   "changed a lot or verification keeps failing.")
    photos: list = st.session_state.setdefault("face_photos", [])
    st.markdown('<p class="muted">Take three photos: looking straight at the camera, slightly to the left, and '
                "slightly to the right. Use even light and keep others out of view.</p>", unsafe_allow_html=True)
    camera_indicator(len(photos) < 3)
    if len(photos) < 3:
        shot = st.camera_input(f"Photo {len(photos) + 1} of 3", key=f"face_cam_{len(photos)}")
        if shot is not None:
            photos.append((shot.getvalue(), shot.type or "image/jpeg"))
            st.rerun()
    if photos:
        st.image([p[0] for p in photos], width=160)
        save, reset = st.columns([1, 4])
        if save.button("Save face profile", type="primary"):
            with st.spinner("Creating your face profile…"):
                try:
                    api.post("/students/me/face",
                             files=[("files", (f"face_{i}.jpg", data, mime)) for i, (data, mime) in enumerate(photos)])
                    st.session_state["face_photos"] = []
                    refresh_profile()
                    st.success("Face profile saved.")
                    st.rerun()
                except ApiError as exc:
                    st.error(exc.detail)
        if reset.button("Retake photos"):
            st.session_state["face_photos"] = []
            st.rerun()


# --------------------------------------------------------------- history
def history_page() -> None:
    st.title("Exam history")
    try:
        history = api.get("/students/me/history")
    except ApiError as exc:
        st.error(exc.detail)
        return
    if not history:
        st.markdown("You haven't taken any exams yet.")
        return
    rows = []
    for item in history:
        s, r = item["session"], item["result"]
        rows.append({
            "Exam": s["exam_title"],
            "Status": SESSION_STATUS_LABELS.get(s["status"], s["status"]),
            "Started": fmt_dt(s["started_at"]),
            "Submitted": fmt_dt(s["submitted_at"]),
            "Score": f"{r['score']:g} / {r['max_score']:g}" if r else "–",
            "Percentage": f"{r['percentage']:.1f}%" if r else "–",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# --------------------------------------------------------------- privacy
def privacy_page(student: dict) -> None:
    st.title("Profile and privacy")
    with st.form("profile"):
        st.markdown("#### Profile")
        full_name = st.text_input("Full name", value=student["full_name"])
        st.text_input("Email", value=student["email"], disabled=True)
        st.text_input("Student number", value=student["student_number"], disabled=True)
        if st.form_submit_button("Save profile"):
            try:
                api.patch("/students/me", json={"full_name": full_name})
                refresh_profile()
                st.success("Profile saved.")
            except ApiError as exc:
                st.error(exc.detail)
    with st.form("password"):
        st.markdown("#### Change password")
        current = st.text_input("Current password", type="password")
        new = st.text_input("New password", type="password")
        if st.form_submit_button("Change password"):
            try:
                api.patch("/students/me", json={"current_password": current, "new_password": new})
                st.success("Password changed.")
            except ApiError as exc:
                st.error(exc.detail)

    st.markdown("#### Biometric data")
    if student["has_face_profile"]:
        st.markdown("Deleting your face profile means you'll need to register again before your next exam.")
        if st.button("Delete my face profile"):
            api.delete("/students/me/face")
            refresh_profile()
            st.rerun()
    if student["biometric_consent_at"]:
        st.markdown(f"You consented to biometric processing on {fmt_dt(student['biometric_consent_at'])}. "
                    "Withdrawing consent deletes your face profile; you won't be able to take proctored exams "
                    "until you consent again.")
        if st.button("Withdraw consent"):
            api.post("/students/me/consent", json={"biometric_consent": False})
            refresh_profile()
            st.rerun()
    st.markdown('<p class="muted">To have all your exam records and monitoring data erased, contact your '
                "examination office.</p>", unsafe_allow_html=True)


# ------------------------------------------------------------------ main
if not api.token:
    auth_page()
    st.stop()

student = st.session_state.get("student") or refresh_profile()
page = st.session_state.setdefault("page", "exams")

if page == "exam" and st.session_state.get("exam_id"):
    render_exam(st.session_state["exam_id"])
    st.stop()

with st.sidebar:
    st.markdown(f"**{student['full_name']}**  \n{student['student_number']}")
    pages = {"exams": "My exams", "face": "Face registration", "history": "Exam history", "privacy": "Profile and privacy"}
    choice = st.radio("Go to", list(pages), format_func=pages.get, index=list(pages).index(page)
                      if page in pages else 0, label_visibility="collapsed")
    if choice != page:
        st.session_state["page"] = page = choice
    st.button("Sign out", on_click=sign_out)

try:
    {"exams": lambda: exams_page(student), "face": lambda: face_page(student),
     "history": history_page, "privacy": lambda: privacy_page(student)}[page]()
except ApiError as exc:
    if exc.status == 401:
        st.warning("Your session expired. Sign in again.")
        sign_out()
    else:
        st.error(exc.detail)
