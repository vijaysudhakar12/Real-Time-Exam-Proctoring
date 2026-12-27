"""Lightweight stand-ins for the ML models."""
from __future__ import annotations

import numpy as np

from src.detection.types import BoundingBox, FaceDetection, HeadDirection, HeadPose, ObjectDetection

BRIGHT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
DARK = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)


class FakeRecognizer:
    """Bright images belong to 'person A', dark images to 'person B'."""

    model_name = "FakeNet"
    threshold = 0.30

    def embed(self, frame, require_single_face=True):
        return BRIGHT.copy() if float(frame.mean()) > 127 else DARK.copy()


class FakeFaceDetector:
    available = True
    backend = "fake"

    def __init__(self, count: int = 1):
        self.count = count

    def detect(self, frame):
        return [FaceDetection(BoundingBox(10 + 40 * i, 10, 30, 30), 0.95) for i in range(self.count)]


class FakeHeadPose:
    def __init__(self, direction=HeadDirection.CENTER):
        self.direction = direction

    def estimate(self, frame):
        return HeadPose(0.0, 0.0, 0.0, self.direction, 0.5)


class FakeObjects:
    def __init__(self, labels=()):
        self.labels = labels

    def detect(self, frame):
        return [ObjectDetection(label, 0.9, BoundingBox(5, 5, 20, 20)) for label in self.labels]


def image(value: int = 200, size: int = 128) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.uint8)


def jpeg_bytes(value: int = 200, size: int = 128) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", image(value, size))
    assert ok
    return buf.tobytes()
