"""Student exam flow: instructions and consent, identity check, live exam, submission."""
from __future__ import annotations

import time
from datetime import datetime, timezone

import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from app.api_client import ApiClient, ApiError
from app.ui import SESSION_STATUS_LABELS, camera_indicator, fmt_clock, parse_dt
from app.webcam import MEDIA_CONSTRAINTS, RTC_CONFIGURATION, ProctorStream, ProctorVideoProcessor

LOW_TIME_SECONDS = 120


def _api() -> ApiClient:
    return st.session_state["api"]


def _stop_stream() -> None:
    stream: ProctorStream | None = st.session_state.pop("proctor_stream", None)
    if stream:
        stream.stop()


def _leave_exam() -> None:
    _stop_stream()
    for key in ("exam_id", "session", "questions", "answers", "current_q", "verify_result"):
        st.session_state.pop(key, None)
    st.session_state["page"] = "exams"


# ------------------------------------------------------------- step 1
def _instructions(exam: dict) -> None:
    st.subheader("Before you begin")
    st.markdown(exam.get("instructions") or "Answer every question within the time limit.")
    st.markdown(
        f"You have **{exam['duration_minutes']} minutes** to answer **{exam['question_count']} questions** "
        f"worth {exam['total_marks']:g} marks in total."
    )
    with st.container(border=True):
        st.markdown("#### Webcam monitoring")
        st.markdown(
            "During this exam your webcam is analysed to check that you are present, that you are the "
            "registered student, and that no phone or other person is in view. Your face is compared with "
            "your registered face profile at regular intervals.\n\n"
            "When something is flagged, an encrypted snapshot is kept for review. A staff member reviews "
            "every flag before any decision is made; a flag on its own is not a finding of misconduct. "
            "Snapshots are deleted automatically after the retention period. A red indicator stays on "
            "screen whenever monitoring is active."
        )
        consent = st.checkbox("I understand and agree to webcam monitoring for this exam.", key="monitor_consent")
    if st.button("Continue to identity check", type="primary", disabled=not consent):
        try:
            st.session_state["session"] = _api().post(f"/exams/{exam['id']}/sessions",
                                                      json={"monitoring_consent": True})
            st.rerun()
        except ApiError as exc:
            st.error(exc.detail)


# ------------------------------------------------------------- step 2
def _identity_check(session: dict) -> None:
    st.subheader("Confirm it's you")
    st.markdown(
        '<p class="muted">Sit facing the camera in good light, with nobody else in view, then take a photo. '
        "The photo is compared with your registered face profile and is not stored.</p>",
        unsafe_allow_html=True,
    )
    photo = st.camera_input("Identity photo", label_visibility="collapsed")
    if photo is not None and st.button("Verify my identity", type="primary"):
        with st.spinner("Comparing with your face profile…"):
            try:
                st.session_state["verify_result"] = _api().post(
                    f"/sessions/{session['id']}/verify-face",
                    files={"file": ("identity.jpg", photo.getvalue(), photo.type or "image/jpeg")},
                )
                st.session_state["session"] = _api().get(f"/sessions/{session['id']}")
            except ApiError as exc:
                st.error(exc.detail)
    result = st.session_state.get("verify_result")
    if result:
        (st.success if result["verified"] else st.warning)(result["message"])
    if st.session_state["session"].get("identity_verified_at"):
        st.divider()
        st.markdown(
            "When you start, the timer begins and cannot be paused. Allow camera access in the next step "
            "and keep the camera preview running for the whole exam."
        )
        if st.button("Start exam", type="primary"):
            try:
                st.session_state["session"] = _api().post(f"/sessions/{session['id']}/start")
                st.rerun()
            except ApiError as exc:
                st.error(exc.detail)


# ------------------------------------------------------------- step 3
def _load_questions(session_id: int) -> None:
    data = _api().get(f"/sessions/{session_id}/questions")
    st.session_state["session"] = data["session"]
    st.session_state["questions"] = data["questions"]
    st.session_state["answers"] = {int(k): v for k, v in data["answers"].items()}
    st.session_state.setdefault("current_q", 0)


def _save_answer(session_id: int, question_id: int, widget_key: str) -> None:
    value = st.session_state.get(widget_key)
    answer = "" if value is None else str(value)
    try:
        _api().put(f"/sessions/{session_id}/answers/{question_id}", json={"answer": answer})
        st.session_state["answers"][question_id] = answer
        st.session_state["save_error"] = None
    except ApiError as exc:
        st.session_state["save_error"] = exc.detail


def _submit(session_id: int) -> None:
    _stop_stream()
    try:
        _api().post(f"/sessions/{session_id}/submit")
    except ApiError:
        pass  # already submitted by the server when time ran out
    st.session_state["session"] = _api().get(f"/sessions/{session_id}")


@st.fragment(run_every=1)
def _timer(session: dict) -> None:
    deadline = parse_dt(session.get("deadline_at"))
    remaining = int((deadline - datetime.now(timezone.utc)).total_seconds()) if deadline else 0
    low = " low" if remaining <= LOW_TIME_SECONDS else ""
    st.markdown(f'<div class="timer-label">Time left</div><div class="timer{low}" role="timer">'
                f"{fmt_clock(remaining)}</div>", unsafe_allow_html=True)
    stream: ProctorStream | None = st.session_state.get("proctor_stream")
    if remaining <= 0 or (stream and stream.session_ended):
        _submit(session["id"])
        st.rerun(scope="app")


@st.fragment(run_every=2)
def _monitor_status() -> None:
    stream: ProctorStream | None = st.session_state.get("proctor_stream")
    if stream is None:
        return
    if stream.error:
        st.error(stream.error)
        return
    status = stream.status
    level = status.get("level", "CONNECTING")
    if level == "OK" and stream.connected:
        body = "You're all set. Keep your face in view."
    elif not stream.connected and level == "OK":
        level, body = "CONNECTING", "Waiting for camera frames. Click Start on the camera preview."
    else:
        body = " ".join(status.get("messages", [])) or "Checking…"
    st.markdown(f'<div class="status {level}" role="status" aria-live="polite">{body}</div>', unsafe_allow_html=True)


def _answer_widget(session_id: int, question: dict) -> None:
    qid = question["id"]
    key = f"answer_{qid}"
    saved = st.session_state["answers"].get(qid, "")
    args = (session_id, qid, key)
    if question["options"]:
        index = question["options"].index(saved) if saved in question["options"] else None
        st.radio("Your answer", question["options"], index=index, key=key, on_change=_save_answer, args=args)
    else:
        st.text_area("Your answer", value=saved, key=key, height=140, max_chars=10000, on_change=_save_answer,
                     args=args, help="Your answer saves when you click outside the box.")


def _live_exam(session: dict) -> None:
    if "questions" not in st.session_state:
        try:
            _load_questions(session["id"])
        except ApiError as exc:
            st.error(exc.detail)
            return
        session = st.session_state["session"]
    if "proctor_stream" not in st.session_state:
        st.session_state["proctor_stream"] = ProctorStream(_api().proctoring_ws_url(session["id"]))
    stream: ProctorStream = st.session_state["proctor_stream"]
    questions, answers = st.session_state["questions"], st.session_state["answers"]

    head_left, head_mid, head_right = st.columns([5, 2, 2])
    with head_left:
        st.markdown(f"### {session['exam_title']}")
    with head_mid:
        _timer(session)
    with head_right:
        camera_indicator(True)

    main, side = st.columns([3, 1.25], gap="large")
    with side:
        ctx = webrtc_streamer(
            key=f"proctor-{session['id']}",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints=MEDIA_CONSTRAINTS,
            video_processor_factory=lambda: ProctorVideoProcessor(stream),
            async_processing=True,
            desired_playing_state=True,
        )
        if not ctx.state.playing:
            st.warning("Your camera is not running. Click Start and allow camera access to continue being monitored.")
        _monitor_status()
        answered = sum(1 for q in questions if answers.get(q["id"]))
        st.progress(answered / len(questions), text=f"{answered} of {len(questions)} answered")

    with main:
        index = min(st.session_state.get("current_q", 0), len(questions) - 1)
        question = questions[index]
        st.markdown(
            f'<div class="sheet"><div class="qnum">Question {index + 1} of {len(questions)}, '
            f'{question["marks"]:g} mark{"s" if question["marks"] != 1 else ""}</div>'
            f'<div class="qtext">{_escape(question["text"])}</div></div>',
            unsafe_allow_html=True,
        )
        _answer_widget(session["id"], question)
        if st.session_state.get("save_error"):
            st.error(st.session_state["save_error"])

        prev_col, next_col, _ = st.columns([1, 1, 3])
        if prev_col.button("Previous", disabled=index == 0, use_container_width=True):
            st.session_state["current_q"] = index - 1
            st.rerun()
        if next_col.button("Next", disabled=index == len(questions) - 1, use_container_width=True):
            st.session_state["current_q"] = index + 1
            st.rerun()

        st.markdown('<p class="muted">Go to question</p>', unsafe_allow_html=True)
        cols = st.columns(min(len(questions), 10))
        for i, q in enumerate(questions):
            mark = "●" if answers.get(q["id"]) else "○"
            if cols[i % len(cols)].button(f"{i + 1} {mark}", key=f"nav_{q['id']}",
                                          type="primary" if i == index else "secondary"):
                st.session_state["current_q"] = i
                st.rerun()

        st.divider()
        unanswered = len(questions) - sum(1 for q in questions if answers.get(q["id"]))
        with st.popover("Submit exam"):
            if unanswered:
                st.warning(f"{unanswered} question{'s are' if unanswered != 1 else ' is'} still unanswered.")
            st.markdown("You can't change your answers after submitting.")
            if st.button("Submit my answers", type="primary"):
                _submit(session["id"])
                st.rerun()


def _escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace("\n", "<br>"))


# ------------------------------------------------------------- step 4
def _finished(session: dict) -> None:
    camera_indicator(False)
    st.subheader(SESSION_STATUS_LABELS.get(session["status"], session["status"]))
    st.markdown("Your answers have been recorded and monitoring has stopped.")
    try:
        history = _api().get("/students/me/history")
        item = next((h for h in history if h["session"]["id"] == session["id"]), None)
    except ApiError:
        item = None
    if item and item.get("result"):
        result = item["result"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Score", f"{result['score']:g} / {result['max_score']:g}")
        c2.metric("Percentage", f"{result['percentage']:.1f}%")
        c3.metric("Outcome", "Pass" if result["passed"] else "Not passed")
        if result["needs_manual_grading"]:
            st.info("Some answers need marking by staff, so your final score may change.")
    st.button("Back to my exams", on_click=_leave_exam)


# ---------------------------------------------------------------- entry
def render_exam(exam_id: int) -> None:
    api = _api()
    st.button("Back to my exams", key="back_top", on_click=_leave_exam)
    try:
        exam = api.get(f"/exams/{exam_id}")
        if exam.get("session_id") and "session" not in st.session_state:
            st.session_state["session"] = api.get(f"/sessions/{exam['session_id']}")
    except ApiError as exc:
        st.error(exc.detail)
        return

    session = st.session_state.get("session")
    if session and session["status"] == "IN_PROGRESS":
        # Refresh from the server so expiry is enforced server-side.
        if time.monotonic() - st.session_state.get("session_checked", 0) > 15:
            session = st.session_state["session"] = api.get(f"/sessions/{session['id']}")
            st.session_state["session_checked"] = time.monotonic()

    if session is None or session.get("monitoring_consent_at") is None:
        st.title(exam["title"])
        _instructions(exam)
    elif session["status"] == "NOT_STARTED":
        st.title(exam["title"])
        _identity_check(session)
    elif session["status"] == "IN_PROGRESS":
        _live_exam(session)
    else:
        st.title(exam["title"])
        _finished(session)
