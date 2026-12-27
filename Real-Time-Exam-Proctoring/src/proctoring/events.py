"""Proctoring event vocabulary shared by the rule engine, database and API."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EventType(str, Enum):
    FACE_NOT_VISIBLE = "FACE_NOT_VISIBLE"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    IDENTITY_MISMATCH = "IDENTITY_MISMATCH"
    HEAD_DIRECTION_ALERT = "HEAD_DIRECTION_ALERT"
    PHONE_DETECTED = "PHONE_DETECTED"
    STUDENT_LEFT_CAMERA = "STUDENT_LEFT_CAMERA"
    PROHIBITED_OBJECT = "PROHIBITED_OBJECT"  # other objects listed in PROHIBITED_OBJECTS


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ReviewStatus(str, Enum):
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"  # reviewer agrees it needs follow-up
    DISMISSED = "DISMISSED"  # reviewer judged it a false positive or harmless


DEFAULT_SEVERITY: dict[EventType, Severity] = {
    EventType.FACE_NOT_VISIBLE: Severity.MEDIUM,
    EventType.MULTIPLE_FACES: Severity.HIGH,
    EventType.IDENTITY_MISMATCH: Severity.HIGH,
    EventType.HEAD_DIRECTION_ALERT: Severity.LOW,
    EventType.PHONE_DETECTED: Severity.HIGH,
    EventType.STUDENT_LEFT_CAMERA: Severity.HIGH,
    EventType.PROHIBITED_OBJECT: Severity.MEDIUM,
}

EVENT_DESCRIPTIONS: dict[EventType, str] = {
    EventType.FACE_NOT_VISIBLE: "No face was visible for longer than the allowed time.",
    EventType.MULTIPLE_FACES: "More than one face was visible for a sustained period.",
    EventType.IDENTITY_MISMATCH: "The live face did not match the registered face in consecutive checks.",
    EventType.HEAD_DIRECTION_ALERT: "Head turned away from the screen for a sustained period. Often innocent.",
    EventType.PHONE_DETECTED: "A mobile phone was detected in several recent frames.",
    EventType.STUDENT_LEFT_CAMERA: "The student was out of view for an extended period.",
    EventType.PROHIBITED_OBJECT: "An object prohibited by the exam policy was detected.",
}


@dataclass
class DetectedEvent:
    event_type: EventType
    severity: Severity
    timestamp: float  # epoch seconds
    confidence: float | None = None
    duration_seconds: float | None = None
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "event_type": self.event_type.value,
            "severity": self.severity.value,
            "timestamp": self.timestamp,
            "confidence": None if self.confidence is None else round(self.confidence, 3),
            "duration_seconds": None if self.duration_seconds is None else round(self.duration_seconds, 1),
            "details": self.details,
            "description": EVENT_DESCRIPTIONS[self.event_type],
        }
