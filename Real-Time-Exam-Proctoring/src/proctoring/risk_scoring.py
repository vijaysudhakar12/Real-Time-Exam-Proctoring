"""Session risk scoring to help reviewers prioritise, never to decide outcomes.

A transparent weighted heuristic is used by default. Once enough sessions have
been reviewed by administrators, a scikit-learn logistic regression can be fitted
on those review outcomes so the ranking reflects how reviewers actually judge events.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.proctoring.events import EventType, Severity

FEATURE_NAMES = [f"count_{t.value}" for t in EventType] + ["high_severity_count", "absence_seconds"]

HEURISTIC_WEIGHTS = {
    EventType.FACE_NOT_VISIBLE: 4,
    EventType.MULTIPLE_FACES: 15,
    EventType.IDENTITY_MISMATCH: 25,
    EventType.HEAD_DIRECTION_ALERT: 2,
    EventType.PHONE_DETECTED: 20,
    EventType.STUDENT_LEFT_CAMERA: 12,
    EventType.PROHIBITED_OBJECT: 8,
}


@dataclass
class EventSummary:
    event_type: EventType
    severity: Severity
    duration_seconds: float | None = None
    dismissed: bool = False


def session_features(events: list[EventSummary]) -> np.ndarray:
    counts = {t: 0 for t in EventType}
    high = 0
    absence = 0.0
    for event in events:
        if event.dismissed:
            continue
        counts[event.event_type] += 1
        high += event.severity == Severity.HIGH
        if event.event_type in (EventType.FACE_NOT_VISIBLE, EventType.STUDENT_LEFT_CAMERA) and event.duration_seconds:
            absence += event.duration_seconds
    return np.array([counts[t] for t in EventType] + [high, absence], dtype=float)


def heuristic_risk(events: list[EventSummary]) -> float:
    """0-100. Dismissed events are ignored; repeated events have diminishing weight."""
    score = 0.0
    per_type: dict[EventType, int] = {}
    for event in events:
        if event.dismissed:
            continue
        n = per_type.get(event.event_type, 0)
        score += HEURISTIC_WEIGHTS[event.event_type] / (1 + 0.5 * n)
        per_type[event.event_type] = n + 1
    return float(min(100.0, round(score, 1)))


class LearnedRiskModel:
    MIN_SAMPLES = 20

    def __init__(self):
        self.model = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> bool:
        """Fit on reviewed sessions (label 1 = reviewer confirmed at least one event)."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        labels = np.asarray(labels).astype(int)
        if len(labels) < self.MIN_SAMPLES or len(set(labels.tolist())) < 2:
            return False
        self.model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        self.model.fit(np.asarray(features, dtype=float), labels)
        return True

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fitted.")
        return self.model.predict_proba(np.atleast_2d(features))[:, 1] * 100.0
