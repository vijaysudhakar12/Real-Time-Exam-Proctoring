"""Plain data types shared by the detectors, the rule engine and the API."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return max(self.width, 0) * max(self.height, 0)

    def clip(self, frame_width: int, frame_height: int) -> "BoundingBox":
        x = max(0, min(self.x, frame_width - 1))
        y = max(0, min(self.y, frame_height - 1))
        width = max(0, min(self.width, frame_width - x))
        height = max(0, min(self.height, frame_height - y))
        return BoundingBox(x, y, width, height)


@dataclass(frozen=True)
class FaceDetection:
    box: BoundingBox
    confidence: float | None = None


@dataclass(frozen=True)
class ObjectDetection:
    label: str
    confidence: float
    box: BoundingBox


class HeadDirection(str, Enum):
    CENTER = "CENTER"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    UP = "UP"
    DOWN = "DOWN"


@dataclass(frozen=True)
class HeadPose:
    yaw: float  # degrees, positive = student turned to their left
    pitch: float  # degrees, positive = looking up
    roll: float
    direction: HeadDirection
    gaze_horizontal: float | None = None  # 0 = far left, 0.5 = centre, 1 = far right (image space)


@dataclass
class VerificationResult:
    distance: float
    threshold: float
    verified: bool
    confidence: float  # confidence in the verdict (match or mismatch), 0..1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FrameAnalysis:
    frame_width: int
    frame_height: int
    faces: list[FaceDetection] = field(default_factory=list)
    head_pose: HeadPose | None = None
    objects: list[ObjectDetection] = field(default_factory=list)
    identity: VerificationResult | None = None
    processing_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def face_count(self) -> int:
        return len(self.faces)

    def to_dict(self) -> dict:
        return {
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "face_count": self.face_count,
            "faces": [
                {"box": asdict(face.box), "confidence": face.confidence} for face in self.faces
            ],
            "head_pose": (
                {
                    "yaw": round(self.head_pose.yaw, 1),
                    "pitch": round(self.head_pose.pitch, 1),
                    "roll": round(self.head_pose.roll, 1),
                    "direction": self.head_pose.direction.value,
                    "gaze_horizontal": self.head_pose.gaze_horizontal,
                }
                if self.head_pose
                else None
            ),
            "objects": [
                {"label": obj.label, "confidence": round(obj.confidence, 3), "box": asdict(obj.box)}
                for obj in self.objects
            ],
            "identity": self.identity.to_dict() if self.identity else None,
            "processing_ms": round(self.processing_ms, 1),
            "warnings": list(self.warnings),
        }
