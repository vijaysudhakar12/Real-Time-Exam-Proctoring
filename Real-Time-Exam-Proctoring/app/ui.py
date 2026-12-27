"""Shared look and helpers for the Streamlit apps.

Palette: ink #1C2B39, paper #F6F7F9, rule #D5DAE1, graphite #5B6573, ledger blue #2457A6,
amber #9A6412, flag red #B3261E, clear green #2E7D4F. IBM Plex Sans for the interface and
Source Serif 4 for exam questions, so the question sheet reads like a printed paper.
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
:root {
  --ink: #1C2B39; --paper: #F6F7F9; --rule: #D5DAE1; --graphite: #5B6573;
  --ledger: #2457A6; --amber: #9A6412; --flag: #B3261E; --clear: #2E7D4F;
}
html, body, [class*="css"], .stMarkdown, .stButton button, input, textarea, select {
  font-family: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
h1, h2, h3 { color: var(--ink); font-weight: 600; letter-spacing: -0.01em; }
h1 { font-size: 1.75rem; } h2 { font-size: 1.35rem; } h3 { font-size: 1.1rem; }
.block-container { padding-top: 2.2rem; max-width: 1200px; }
.muted { color: var(--graphite); font-size: 0.92rem; }
.sheet {
  background: #fff; border: 1px solid var(--rule); border-left: 4px solid var(--ink);
  padding: 1.4rem 1.6rem 1.2rem; margin-bottom: 1rem;
}
.sheet .qnum { color: var(--graphite); font-size: 0.85rem; margin-bottom: 0.4rem; }
.sheet .qtext {
  font-family: 'Source Serif 4', Georgia, 'Times New Roman', serif;
  font-size: 1.22rem; line-height: 1.6; color: var(--ink); max-width: 68ch;
}
.camera-pill {
  display: inline-flex; align-items: center; gap: 0.5rem; padding: 0.3rem 0.75rem;
  border: 1px solid var(--flag); color: var(--flag); background: #fff; border-radius: 999px;
  font-size: 0.85rem; font-weight: 500;
}
.camera-pill.off { border-color: var(--rule); color: var(--graphite); }
.camera-pill .dot { width: 0.55rem; height: 0.55rem; border-radius: 50%; background: var(--flag); }
.camera-pill.off .dot { background: var(--rule); }
@media (prefers-reduced-motion: no-preference) {
  .camera-pill:not(.off) .dot { animation: pulse 2s ease-in-out infinite; }
}
@keyframes pulse { 50% { opacity: 0.35; } }
.timer { font-variant-numeric: tabular-nums; font-size: 1.9rem; font-weight: 600; color: var(--ink); line-height: 1; }
.timer.low { color: var(--flag); }
.timer-label { color: var(--graphite); font-size: 0.85rem; }
.status { padding: 0.65rem 0.85rem; border-left: 3px solid var(--clear); background: #fff; margin: 0.5rem 0; }
.status.WARNING { border-left-color: var(--amber); }
.status.CONNECTING, .status.OFFLINE { border-left-color: var(--rule); }
.badge { display: inline-block; padding: 0.05rem 0.5rem; border-radius: 3px; font-size: 0.8rem; font-weight: 500; }
.badge.HIGH { background: #F7E3E1; color: var(--flag); }
.badge.MEDIUM { background: #F5EBDB; color: var(--amber); }
.badge.LOW { background: #E6ECF5; color: var(--ledger); }
.stButton button:focus-visible { outline: 2px solid var(--ledger); outline-offset: 2px; }
</style>
"""


class _IgnoreWindowsConnectionReset(logging.Filter):
    """Hide asyncio's noisy, harmless WinError 10054 tracebacks when a browser drops a connection."""

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        if isinstance(exc, ConnectionResetError):
            return False
        return "WinError 10054" not in record.getMessage()


def _quiet_windows_connection_resets() -> None:
    if not sys.platform.startswith("win"):
        return
    logger = logging.getLogger("asyncio")
    if not any(isinstance(f, _IgnoreWindowsConnectionReset) for f in logger.filters):
        logger.addFilter(_IgnoreWindowsConnectionReset())


def setup_page(title: str, icon: str) -> None:
    _quiet_windows_connection_resets()
    st.set_page_config(page_title=title, page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)


def camera_indicator(active: bool) -> None:
    label = "Camera on, monitoring active" if active else "Camera off"
    css = "camera-pill" if active else "camera-pill off"
    st.markdown(f'<span class="{css}" role="status"><span class="dot"></span>{label}</span>', unsafe_allow_html=True)


def severity_badge(severity: str) -> str:
    return f'<span class="badge {severity}">{severity.title()}</span>'


def parse_dt(value: str | None) -> datetime | None:
    """API datetimes are naive UTC."""
    if not value:
        return None
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def fmt_dt(value: str | None) -> str:
    parsed = parse_dt(value)
    return parsed.astimezone().strftime("%d %b %Y, %H:%M") if parsed else "–"


def fmt_clock(seconds: int | float | None) -> str:
    if seconds is None:
        return "–"
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def human_event(event_type: str) -> str:
    return {
        "FACE_NOT_VISIBLE": "Face not visible",
        "MULTIPLE_FACES": "Multiple faces",
        "IDENTITY_MISMATCH": "Identity mismatch",
        "HEAD_DIRECTION_ALERT": "Sustained head turn",
        "PHONE_DETECTED": "Phone detected",
        "STUDENT_LEFT_CAMERA": "Left camera view",
        "PROHIBITED_OBJECT": "Prohibited object",
    }.get(event_type, event_type.replace("_", " ").capitalize())


SESSION_STATUS_LABELS = {
    None: "Not started",
    "NOT_STARTED": "Ready to start",
    "IN_PROGRESS": "In progress",
    "SUBMITTED": "Submitted",
    "AUTO_SUBMITTED": "Submitted when time ran out",
    "TERMINATED": "Ended by an administrator",
}
