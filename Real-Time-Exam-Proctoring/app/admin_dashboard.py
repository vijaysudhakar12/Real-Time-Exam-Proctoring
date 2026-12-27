"""Administrator app: analytics, live monitoring, event review, exams, students and reports.

Run with:  streamlit run app/admin_dashboard.py --server.port 8502   (or `python main.py admin`)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.api_client import ApiClient, ApiError  # noqa: E402
from app.ui import SESSION_STATUS_LABELS, fmt_clock, fmt_dt, human_event, setup_page, severity_badge  # noqa: E402

setup_page("Proctoring admin", "🛡️")

if "admin_api" not in st.session_state:
    st.session_state["admin_api"] = ApiClient()
api: ApiClient = st.session_state["admin_api"]

EVENT_TYPES = ["FACE_NOT_VISIBLE", "MULTIPLE_FACES", "IDENTITY_MISMATCH", "HEAD_DIRECTION_ALERT",
               "PHONE_DETECTED", "STUDENT_LEFT_CAMERA", "PROHIBITED_OBJECT"]


def login_page() -> None:
    st.title("Proctoring administration")
    with st.form("admin_login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            try:
                token = api.post("/auth/admin/login", json={"username": username, "password": password})
                api.token = token["access_token"]
                st.session_state["admin_name"] = token["display_name"]
                st.rerun()
            except ApiError as exc:
                st.error(exc.detail)


def exam_options() -> dict[int, str]:
    return {e["id"]: e["title"] for e in api.get("/admin/exams")}


# ----------------------------------------------------------------- overview
def overview_page() -> None:
    st.title("Overview")
    stats = api.get("/admin/dashboard/stats")
    row1 = st.columns(4)
    row1[0].metric("Registered students", stats["total_students"],
                   help=f"{stats['students_with_face_profile']} with a face profile")
    row1[1].metric("Exams", stats["total_exams"], help=f"{stats['published_exams']} published")
    row1[2].metric("Active now", stats["active_sessions"])
    row1[3].metric("Completed attempts", stats["completed_sessions"])
    row2 = st.columns(4)
    row2[0].metric("Flags raised", stats["total_events"])
    row2[1].metric("Awaiting review", stats["pending_reviews"])
    row2[2].metric("High severity", stats["events_by_severity"].get("HIGH", 0))
    row2[3].metric("Dismissed after review", stats["events_by_review_status"].get("DISMISSED", 0))
    if stats["pending_reviews"]:
        if st.button(f"Review {stats['pending_reviews']} pending flag{'s' if stats['pending_reviews'] != 1 else ''}",
                     type="primary"):
            st.session_state["admin_page"] = "review"
            st.rerun()

    left, right = st.columns(2)
    with left:
        st.markdown("#### Flags by type")
        df = pd.DataFrame({"Flags": {human_event(k): v for k, v in stats["events_by_type"].items()}})
        st.bar_chart(df, horizontal=True, color="#2457A6")
    with right:
        st.markdown("#### Flags in the last 7 days")
        df = pd.DataFrame({"Flags": stats["events_last_7_days"]})
        st.bar_chart(df, color="#1C2B39")

    st.markdown("#### Recent attempts")
    sessions = api.get("/admin/sessions")[:15]
    if sessions:
        st.dataframe(_sessions_frame(sessions), hide_index=True, use_container_width=True)
    else:
        st.markdown("No attempts yet. Attempts appear here once students start exams.")


def _sessions_frame(sessions: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Session": s["session_id"], "Student": f"{s['student_name']} ({s['student_number']})",
        "Exam": s["exam_title"], "Status": SESSION_STATUS_LABELS.get(s["status"], s["status"]),
        "Started": fmt_dt(s["started_at"]), "Score %": s["percentage"], "Flags": s["event_count"],
        "High": s["high_severity_count"], "Pending review": s["pending_review_count"], "Review priority": s["risk_score"],
    } for s in sessions])


# --------------------------------------------------------------- live view
@st.fragment(run_every=5)
def live_table() -> None:
    sessions = api.get("/admin/monitoring/live")
    if not sessions:
        st.markdown("No exams are in progress right now.")
        return
    for s in sessions:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([3, 2, 2, 3])
            c1.markdown(f"**{s['student_name']}** ({s['student_number']})  \n{s['exam_title']}")
            c2.markdown(f"Time left  \n**{fmt_clock(s['remaining_seconds'])}**")
            stream = "Camera streaming" if s["connected"] else "Camera not connected"
            c3.markdown(f"{stream}  \nFaces in view: {s['face_count'] if s['face_count'] is not None else '–'}")
            messages = " ".join(s["status_messages"]) or ("No issues right now" if s["connected"] else "–")
            c4.markdown(f"{messages}  \nFlags so far: {s['event_count']}")


def live_page() -> None:
    st.title("Live monitoring")
    st.markdown('<p class="muted">Updates every 5 seconds. Shows what the system sees now; '
                "decisions should be based on reviewed flags.</p>", unsafe_allow_html=True)
    live_table()
    with st.expander("End an attempt early"):
        st.markdown("Use this only after reviewing evidence. The student's answers so far are graded.")
        session_id = st.number_input("Session ID", min_value=1, step=1)
        reason = st.text_area("Reason (recorded and shown in reports)")
        confirm = st.checkbox("I have reviewed the evidence for this attempt.")
        if st.button("End attempt", disabled=not (confirm and reason.strip())):
            try:
                api.post(f"/admin/sessions/{int(session_id)}/terminate", json={"reason": reason})
                st.success("Attempt ended.")
            except ApiError as exc:
                st.error(exc.detail)


# ------------------------------------------------------------- review page
def review_page() -> None:
    st.title("Review flags")
    st.markdown('<p class="muted">Flags are prompts for human judgement, not findings. Head turns and brief '
                "absences are often innocent; check the snapshot and context before confirming.</p>",
                unsafe_allow_html=True)
    exams = exam_options()
    f1, f2, f3, f4 = st.columns(4)
    status = f1.selectbox("Review status", ["PENDING", "CONFIRMED", "DISMISSED", "All"],
                          format_func=lambda s: s.title())
    severity = f2.selectbox("Severity", ["All", "HIGH", "MEDIUM", "LOW"], format_func=lambda s: s.title())
    event_type = f3.selectbox("Type", ["All", *EVENT_TYPES], format_func=lambda t: "All" if t == "All" else human_event(t))
    exam_id = f4.selectbox("Exam", ["All", *exams], format_func=lambda e: "All" if e == "All" else exams[e])
    params = {k: v for k, v in {"review_status": status, "severity": severity, "event_type": event_type,
                                "exam_id": exam_id}.items() if v != "All"}
    params["limit"] = 200
    page = api.get("/admin/events", params=params)
    events = page["items"]
    st.markdown(f'<p class="muted">{page["total"]} matching flag{"s" if page["total"] != 1 else ""}'
                f'{", showing the latest 200" if page["total"] > 200 else ""}.</p>', unsafe_allow_html=True)
    if not events:
        st.markdown("Nothing to review with these filters.")
        return
    frame = pd.DataFrame([{
        "ID": e["id"], "When": fmt_dt(e["occurred_at"]), "Student": f"{e['student_name']} ({e['student_number']})",
        "Exam": e["exam_title"], "Flag": human_event(e["event_type"]), "Severity": e["severity"].title(),
        "Confidence": e["confidence"], "Duration (s)": e["duration_seconds"], "Status": e["review_status"].title(),
    } for e in events])
    selection = st.dataframe(frame, hide_index=True, use_container_width=True, on_select="rerun",
                             selection_mode="single-row", key="event_table")
    rows = selection.selection.rows if selection else []
    if not rows:
        st.markdown("Select a flag to see its evidence and record a decision.")
        return
    event = events[rows[0]]
    st.divider()
    left, right = st.columns([3, 2], gap="large")
    with left:
        if event["has_evidence"]:
            try:
                st.image(api.get_bytes(f"/admin/events/{event['id']}/evidence"),
                         caption="Encrypted snapshot taken when the flag was raised", use_container_width=True)
            except ApiError as exc:
                st.warning(exc.detail)
        else:
            st.markdown("No snapshot is stored for this flag (evidence saving was off or it has been deleted "
                        "under the retention policy).")
    with right:
        st.markdown(f"### {human_event(event['event_type'])} {severity_badge(event['severity'])}",
                    unsafe_allow_html=True)
        st.markdown(f"{event['student_name']} ({event['student_number']}), {event['exam_title']}  \n"
                    f"{fmt_dt(event['occurred_at'])}, session {event['session_id']}")
        facts = {k: v for k, v in event["details"].items() if v is not None}
        if event["confidence"] is not None:
            facts["confidence"] = event["confidence"]
        if event["duration_seconds"] is not None:
            facts["duration_seconds"] = event["duration_seconds"]
        st.json(facts, expanded=True)
        if event["reviewed_at"]:
            st.markdown(f'<p class="muted">Last reviewed {fmt_dt(event["reviewed_at"])}</p>', unsafe_allow_html=True)
        notes = st.text_area("Reviewer notes", value=event["review_notes"] or "", key=f"notes_{event['id']}")
        b1, b2, b3 = st.columns(3)
        for col, label, value in ((b1, "Confirm", "CONFIRMED"), (b2, "Dismiss", "DISMISSED"),
                                  (b3, "Mark pending", "PENDING")):
            if col.button(label, key=f"{value}_{event['id']}", type="primary" if value == "CONFIRMED" else "secondary",
                          use_container_width=True):
                api.patch(f"/admin/events/{event['id']}/review", json={"review_status": value, "notes": notes or None})
                st.toast(f"Flag {event['id']} marked {value.lower()}.")
                st.rerun()
        if st.button("Open session timeline", key=f"tl_{event['id']}"):
            st.session_state["timeline_session"] = event["session_id"]
            st.session_state["admin_page"] = "reports"
            st.rerun()


# ---------------------------------------------------------------- exams page
def exams_page() -> None:
    st.title("Exams")
    with st.expander("Create an exam", expanded=False):
        with st.form("create_exam", clear_on_submit=True):
            title = st.text_input("Title")
            description = st.text_area("Description", height=80)
            instructions = st.text_area("Instructions shown to students", height=120)
            c1, c2 = st.columns(2)
            duration = c1.number_input("Duration (minutes)", min_value=1, max_value=600, value=60)
            pass_pct = c2.number_input("Pass mark (%)", min_value=0.0, max_value=100.0, value=50.0)
            if st.form_submit_button("Create exam", type="primary"):
                try:
                    api.post("/admin/exams", json={"title": title, "description": description,
                                                   "instructions": instructions, "duration_minutes": int(duration),
                                                   "pass_percentage": pass_pct})
                    st.success("Exam created. Add questions, then publish it.")
                except ApiError as exc:
                    st.error(exc.detail)
    exams = api.get("/admin/exams")
    if not exams:
        st.markdown("No exams yet. Create one above.")
        return
    for exam in exams:
        state = "Published" if exam["is_published"] else "Draft"
        with st.expander(f"{exam['title']} ({state}, {exam['question_count']} questions, "
                         f"{exam['session_count']} attempts)"):
            _exam_editor(exam)


def _exam_editor(exam: dict) -> None:
    eid = exam["id"]
    locked = exam["session_count"] > 0
    c1, c2, c3 = st.columns(3)
    c1.metric("Duration", f"{exam['duration_minutes']} min")
    c2.metric("Total marks", f"{exam['total_marks']:g}")
    c3.metric("Pass mark", f"{exam['pass_percentage']:g}%")
    if exam["is_published"]:
        if st.button("Unpublish", key=f"unpub_{eid}"):
            api.patch(f"/admin/exams/{eid}", json={"is_published": False})
            st.rerun()
    elif st.button("Publish", key=f"pub_{eid}", type="primary", disabled=exam["question_count"] == 0):
        try:
            api.patch(f"/admin/exams/{eid}", json={"is_published": True})
            st.rerun()
        except ApiError as exc:
            st.error(exc.detail)

    if exam["questions"]:
        st.dataframe(pd.DataFrame([{
            "#": i + 1, "Type": q["question_type"].replace("_", " ").title(), "Question": q["text"],
            "Options": ", ".join(q["options"] or []), "Answer": q["correct_answer"], "Marks": q["marks"],
        } for i, q in enumerate(exam["questions"])]), hide_index=True, use_container_width=True)
    if locked:
        st.markdown('<p class="muted">Questions are locked because students have started this exam.</p>',
                    unsafe_allow_html=True)
        return
    with st.form(f"q_{eid}", clear_on_submit=True):
        st.markdown("#### Add a question")
        qtype = st.selectbox("Type", ["MULTIPLE_CHOICE", "TRUE_FALSE", "SHORT_ANSWER"],
                             format_func=lambda t: t.replace("_", " ").capitalize())
        text = st.text_area("Question text")
        options = st.text_area("Options, one per line (multiple choice only)")
        answer = st.text_input("Correct answer", help="For multiple choice, copy one option exactly. For true/false, "
                                                       "type True or False. For short answer, leave blank to mark by hand.")
        marks = st.number_input("Marks", min_value=0.5, max_value=100.0, value=1.0, step=0.5)
        if st.form_submit_button("Add question"):
            payload = {"question_type": qtype, "text": text, "marks": marks,
                       "correct_answer": answer.strip() or None,
                       "options": [o.strip() for o in options.splitlines() if o.strip()] or None}
            try:
                api.post(f"/admin/exams/{eid}/questions", json=payload)
                st.rerun()
            except ApiError as exc:
                st.error(exc.detail)
    if exam["questions"]:
        remove = st.selectbox("Remove a question", [None, *[q["id"] for q in exam["questions"]]], key=f"rm_{eid}",
                              format_func=lambda qid: "Choose…" if qid is None else
                              next(q["text"][:80] for q in exam["questions"] if q["id"] == qid))
        if remove and st.button("Remove question", key=f"rmb_{eid}"):
            api.delete(f"/admin/questions/{remove}")
            st.rerun()
    if st.button("Delete exam", key=f"del_{eid}"):
        try:
            api.delete(f"/admin/exams/{eid}")
            st.rerun()
        except ApiError as exc:
            st.error(exc.detail)


# ------------------------------------------------------------- students page
def students_page() -> None:
    st.title("Students")
    query = st.text_input("Search by name, email or student number")
    students = api.get("/admin/students", params={"q": query} if query else None)
    if not students:
        st.markdown("No students match.")
        return
    frame = pd.DataFrame([{
        "ID": s["id"], "Name": s["full_name"], "Student number": s["student_number"], "Email": s["email"],
        "Face profile": "Yes" if s["has_face_profile"] else "No", "Active": "Yes" if s["is_active"] else "No",
        "Registered": fmt_dt(s["created_at"]),
    } for s in students])
    selection = st.dataframe(frame, hide_index=True, use_container_width=True, on_select="rerun",
                             selection_mode="single-row", key="student_table")
    rows = selection.selection.rows if selection else []
    if not rows:
        return
    student = students[rows[0]]
    st.divider()
    st.markdown(f"### {student['full_name']}")
    history = api.get(f"/admin/students/{student['id']}/sessions")
    if history:
        st.dataframe(_sessions_frame(history), hide_index=True, use_container_width=True)
    else:
        st.markdown("No exam attempts yet.")
    c1, c2, c3 = st.columns(3)
    if c1.button("Deactivate account" if student["is_active"] else "Reactivate account"):
        api.patch(f"/admin/students/{student['id']}", json={"is_active": not student["is_active"]})
        st.rerun()
    if student["has_face_profile"] and c2.button("Delete face profile"):
        api.delete(f"/admin/students/{student['id']}/face")
        st.rerun()
    with c3.popover("Erase all data"):
        st.markdown("Permanently deletes the account, attempts, answers, flags, snapshots and face profile.")
        typed = st.text_input("Type the student number to confirm", key=f"erase_{student['id']}")
        if st.button("Erase permanently", disabled=typed.strip().upper() != student["student_number"]):
            api.delete(f"/admin/students/{student['id']}")
            st.rerun()


# -------------------------------------------------------------- reports page
def reports_page() -> None:
    st.title("Reports")
    exams = exam_options()
    tab_exam, tab_timeline, tab_export = st.tabs(["Exam report", "Session timeline", "Exports"])
    with tab_exam:
        if not exams:
            st.markdown("Create an exam to see reports.")
        else:
            exam_id = st.selectbox("Exam", list(exams), format_func=exams.get, key="report_exam")
            report = api.get(f"/admin/reports/exams/{exam_id}")
            c = st.columns(4)
            c[0].metric("Attempts", report["attempts"])
            c[1].metric("Completed", report["completed"])
            c[2].metric("Average", f"{report['average_percentage']:.1f}%" if report["average_percentage"] is not None else "–")
            c[3].metric("Pass rate", f"{report['pass_rate']:.0f}%" if report["pass_rate"] is not None else "–")
            if report["sessions"]:
                st.dataframe(_sessions_frame(report["sessions"]), hide_index=True, use_container_width=True)
                st.markdown('<p class="muted">Review priority ranks attempts by unreviewed flags so reviewers can '
                            "start with the most important. It is not a measure of guilt.</p>", unsafe_allow_html=True)
            st.download_button("Download attempts (CSV)", api.get_bytes(f"/admin/reports/exams/{exam_id}/sessions.csv"),
                               file_name=f"exam-{exam_id}-attempts.csv", mime="text/csv")
    with tab_timeline:
        default = st.session_state.get("timeline_session", 1)
        session_id = st.number_input("Session ID", min_value=1, step=1, value=int(default))
        try:
            data = api.get(f"/admin/sessions/{int(session_id)}/timeline")
        except ApiError as exc:
            st.markdown(exc.detail)
        else:
            s = data["session"]
            st.markdown(f"**{s['student_name']}** ({s['student_number']}), {s['exam_title']}: "
                        f"{SESSION_STATUS_LABELS.get(s['status'], s['status'])}")
            for item in data["timeline"]:
                if item["kind"] == "event":
                    st.markdown(f"{fmt_dt(item['time'])}  {human_event(item['label'])} "
                                f"{severity_badge(item['severity'])} <span class='muted'>"
                                f"{item['review_status'].title()}</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"{fmt_dt(item['time'])}  **{item['label']}**")
    with tab_export:
        st.markdown("Exports include personal data. Store and share them according to your institution's policy.")
        st.download_button("All attempts (CSV)", api.get_bytes("/admin/reports/sessions.csv"),
                           file_name="all-attempts.csv", mime="text/csv")
        st.download_button("All flags (CSV)", api.get_bytes("/admin/reports/events.csv"),
                           file_name="proctoring-flags.csv", mime="text/csv")


# ------------------------------------------------------------- privacy page
def privacy_page() -> None:
    st.title("Data retention")
    st.markdown("Snapshots and flags older than the configured retention periods (EVIDENCE_RETENTION_DAYS and "
                "EVENT_RETENTION_DAYS in .env) are deleted when the policy runs. Schedule "
                "`python main.py retention` daily, or run it now.")
    if st.button("Apply retention policy now"):
        result = api.post("/admin/maintenance/retention")
        st.success(f"Deleted {result['evidence_files_deleted']} snapshot(s) and {result['events_deleted']} flag(s).")


# --------------------------------------------------------------------- main
if not api.token:
    login_page()
    st.stop()

PAGES = {"overview": ("Overview", overview_page), "live": ("Live monitoring", live_page),
         "review": ("Review flags", review_page), "exams": ("Exams", exams_page),
         "students": ("Students", students_page), "reports": ("Reports", reports_page),
         "privacy": ("Data retention", privacy_page)}
current = st.session_state.setdefault("admin_page", "overview")
with st.sidebar:
    st.markdown(f"**{st.session_state.get('admin_name', 'Administrator')}**")
    choice = st.radio("Go to", list(PAGES), index=list(PAGES).index(current), format_func=lambda k: PAGES[k][0],
                      label_visibility="collapsed")
    if choice != current:
        st.session_state["admin_page"] = current = choice
    if st.button("Sign out"):
        st.session_state.clear()
        st.rerun()

try:
    PAGES[current][1]()
except ApiError as exc:
    if exc.status == 401:
        st.session_state.clear()
        st.warning("Your session expired. Sign in again.")
    else:
        st.error(exc.detail)
