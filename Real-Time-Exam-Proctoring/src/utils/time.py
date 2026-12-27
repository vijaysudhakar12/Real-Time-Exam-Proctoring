"""Time helpers. All timestamps are stored as naive UTC datetimes (SQLite has no timezone type)."""
from __future__ import annotations

from datetime import datetime, timezone


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def seconds_between(later: datetime, earlier: datetime) -> float:
    return (later - earlier).total_seconds()
