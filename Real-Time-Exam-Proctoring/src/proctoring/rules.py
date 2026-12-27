"""Duration-, persistence- and cooldown-based rules that turn per-frame observations into events.

Design goals:
* A single frame never creates an event. Conditions must persist for a configurable time
  (or a number of frames within a window).
* Brief detector dropouts (``grace_seconds``) do not reset a running condition.
* Each episode of a condition produces at most one event of each type, and a cooldown
  stops repeated alerts for the same thing.
* Events are signals for human review, not verdicts.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from src.detection.types import HeadDirection
from src.proctoring.events import DEFAULT_SEVERITY, DetectedEvent, EventType, Severity

PHONE_LABEL = "cell phone"


@dataclass
class RuleConfig:
    face_not_visible_seconds: float = 3.0
    left_camera_seconds: float = 10.0
    multiple_faces_seconds: float = 2.0
    head_direction_seconds: float = 5.0
    grace_seconds: float = 1.0
    object_window_frames: int = 5
    object_min_hits: int = 3
    identity_mismatch_consecutive: int = 2
    cooldown_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.left_camera_seconds < self.face_not_visible_seconds:
            raise ValueError("left_camera_seconds must be >= face_not_visible_seconds")
        if not 1 <= self.object_min_hits <= self.object_window_frames:
            raise ValueError("object_min_hits must be between 1 and object_window_frames")


@dataclass
class FrameObservation:
    timestamp: float
    face_count: int
    face_confidences: list[float] = field(default_factory=list)
    head_direction: HeadDirection | None = None
    head_yaw: float | None = None
    head_pitch: float | None = None
    objects: list[tuple[str, float]] = field(default_factory=list)
    identity_checked: bool = False
    identity_verified: bool | None = None
    identity_distance: float | None = None
    identity_confidence: float | None = None


class DurationTracker:
    """Tracks how long a condition has been continuously true, tolerating short gaps."""

    def __init__(self, grace_seconds: float = 0.0):
        self.grace_seconds = grace_seconds
        self.started_at: float | None = None
        self.last_active_at: float | None = None
        self.fired: set[str] = set()  # labels already emitted in this episode

    def update(self, active: bool, now: float) -> float | None:
        """Return the episode duration while active, else ``None``."""
        if active:
            if self.started_at is None:
                self.started_at = now
                self.fired = set()
            self.last_active_at = now
            return now - self.started_at
        if self.started_at is not None and self.last_active_at is not None:
            if now - self.last_active_at > self.grace_seconds:
                self.reset()
        return None

    def reset(self) -> None:
        self.started_at = None
        self.last_active_at = None
        self.fired = set()


class CooldownGate:
    def __init__(self, cooldown_seconds: float):
        self.cooldown_seconds = cooldown_seconds
        self._last: dict[str, float] = {}

    def allow(self, key: str, now: float) -> bool:
        last = self._last.get(key)
        if last is not None and now - last < self.cooldown_seconds:
            return False
        self._last[key] = now
        return True


class RuleEngine:
    def __init__(self, config: RuleConfig | None = None):
        self.config = config or RuleConfig()
        cfg = self.config
        self._absent = DurationTracker(cfg.grace_seconds)
        self._multiple = DurationTracker(cfg.grace_seconds)
        self._direction = {
            d: DurationTracker(cfg.grace_seconds) for d in HeadDirection if d is not HeadDirection.CENTER
        }
        self._object_windows: dict[str, deque[float | None]] = {}
        self._identity_failures = 0
        self._cooldown = CooldownGate(cfg.cooldown_seconds)

    # ------------------------------------------------------------------ helpers
    def _emit_once(
        self,
        tracker: DurationTracker,
        label: str,
        cooldown_key: str,
        now: float,
        event: DetectedEvent,
        out: list[DetectedEvent],
    ) -> None:
        if label in tracker.fired:
            return
        tracker.fired.add(label)  # mark even if suppressed, so the episode is not re-checked
        if self._cooldown.allow(cooldown_key, now):
            out.append(event)

    # ------------------------------------------------------------------- public
    def process(self, obs: FrameObservation) -> list[DetectedEvent]:
        cfg, now = self.config, obs.timestamp
        events: list[DetectedEvent] = []

        # Face absence: short absence -> FACE_NOT_VISIBLE, long absence -> STUDENT_LEFT_CAMERA.
        absent_for = self._absent.update(obs.face_count == 0, now)
        if absent_for is not None:
            if absent_for >= cfg.face_not_visible_seconds:
                self._emit_once(
                    self._absent, "fnv", EventType.FACE_NOT_VISIBLE.value, now,
                    DetectedEvent(EventType.FACE_NOT_VISIBLE, DEFAULT_SEVERITY[EventType.FACE_NOT_VISIBLE],
                                  now, None, absent_for, {"threshold_seconds": cfg.face_not_visible_seconds}),
                    events,
                )
            if absent_for >= cfg.left_camera_seconds:
                self._emit_once(
                    self._absent, "left", EventType.STUDENT_LEFT_CAMERA.value, now,
                    DetectedEvent(EventType.STUDENT_LEFT_CAMERA, DEFAULT_SEVERITY[EventType.STUDENT_LEFT_CAMERA],
                                  now, None, absent_for, {"threshold_seconds": cfg.left_camera_seconds}),
                    events,
                )

        # Multiple faces.
        multiple_for = self._multiple.update(obs.face_count > 1, now)
        if multiple_for is not None and multiple_for >= cfg.multiple_faces_seconds:
            confidences = sorted(obs.face_confidences, reverse=True)
            confidence = confidences[1] if len(confidences) > 1 else None
            self._emit_once(
                self._multiple, "multi", EventType.MULTIPLE_FACES.value, now,
                DetectedEvent(EventType.MULTIPLE_FACES, DEFAULT_SEVERITY[EventType.MULTIPLE_FACES], now,
                              confidence, multiple_for, {"face_count": obs.face_count}),
                events,
            )

        # Sustained head direction (only meaningful with exactly one face).
        current = obs.head_direction if obs.face_count == 1 else None
        for direction, tracker in self._direction.items():
            duration = tracker.update(current is direction, now)
            if duration is not None and duration >= cfg.head_direction_seconds:
                severity = Severity.LOW
                self._emit_once(
                    tracker, "head", f"{EventType.HEAD_DIRECTION_ALERT.value}:{direction.value}", now,
                    DetectedEvent(EventType.HEAD_DIRECTION_ALERT, severity, now, None, duration,
                                  {"direction": direction.value, "yaw": obs.head_yaw, "pitch": obs.head_pitch,
                                   "note": "Sustained head turn. Review in context; not evidence of cheating on its own."}),
                    events,
                )

        # Objects: require persistence across a sliding window of frames.
        seen: dict[str, float] = {}
        for label, confidence in obs.objects:
            label = label.lower()
            seen[label] = max(confidence, seen.get(label, 0.0))
        for label in set(self._object_windows) | set(seen):
            window = self._object_windows.setdefault(label, deque(maxlen=cfg.object_window_frames))
            window.append(seen.get(label))
            hits = [c for c in window if c is not None]
            if len(hits) >= cfg.object_min_hits:
                event_type = EventType.PHONE_DETECTED if label == PHONE_LABEL else EventType.PROHIBITED_OBJECT
                if self._cooldown.allow(f"{event_type.value}:{label}", now):
                    events.append(
                        DetectedEvent(event_type, DEFAULT_SEVERITY[event_type], now, max(hits), None,
                                      {"label": label, "frames_with_object": len(hits),
                                       "window_frames": len(window)})
                    )
                window.clear()

        # Identity: consecutive failed checks (ignore checks without a usable face).
        if obs.identity_checked and obs.identity_verified is not None:
            if obs.identity_verified:
                self._identity_failures = 0
            else:
                self._identity_failures += 1
                if self._identity_failures >= cfg.identity_mismatch_consecutive:
                    if self._cooldown.allow(EventType.IDENTITY_MISMATCH.value, now):
                        events.append(
                            DetectedEvent(EventType.IDENTITY_MISMATCH, DEFAULT_SEVERITY[EventType.IDENTITY_MISMATCH],
                                          now, obs.identity_confidence, None,
                                          {"distance": obs.identity_distance,
                                           "consecutive_failures": self._identity_failures})
                        )
                    self._identity_failures = 0
        return events


def live_status(obs: FrameObservation) -> dict:
    """Immediate, non-punitive feedback for the student's on-screen indicator."""
    messages: list[str] = []
    if obs.face_count == 0:
        messages.append("Your face is not visible. Move back into the camera view.")
    elif obs.face_count > 1:
        messages.append("More than one person is visible.")
    if obs.face_count == 1 and obs.head_direction not in (None, HeadDirection.CENTER):
        messages.append("Please face your screen.")
    if any(label.lower() == PHONE_LABEL for label, _ in obs.objects):
        messages.append("A phone may be visible. Put it away.")
    if obs.identity_checked and obs.identity_verified is False:
        messages.append("Face verification did not match. Make sure your face is well lit.")
    return {"level": "WARNING" if messages else "OK", "messages": messages}
