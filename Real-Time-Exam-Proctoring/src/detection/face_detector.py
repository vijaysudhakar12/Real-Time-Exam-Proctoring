"""Real-time face detection.

Uses the MediaPipe Tasks ``FaceDetector`` (BlazeFace) when its model file is
present, otherwise falls back to OpenCV's Haar cascade. Recent MediaPipe
releases removed the legacy ``mp.solutions`` API, so only the Tasks API is used.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from src.detection.types import BoundingBox, FaceDetection

logger = logging.getLogger(__name__)


class FaceDetectorUnavailable(RuntimeError):
    pass


class FaceDetector:
    def __init__(self, model_path: str | Path | None = None, min_confidence: float = 0.6):
        self.min_confidence = min_confidence
        self.backend = "none"
        self._lock = threading.Lock()  # MediaPipe detectors are not thread-safe
        self._mp_detector = None
        self._cascade = None

        if model_path and Path(model_path).is_file():
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision

                options = vision.FaceDetectorOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                    running_mode=vision.RunningMode.IMAGE,
                    min_detection_confidence=min_confidence,
                )
                self._mp = mp
                self._mp_detector = vision.FaceDetector.create_from_options(options)
                self.backend = "mediapipe"
            except Exception as exc:  # pragma: no cover - depends on local install
                logger.warning("MediaPipe face detector unavailable (%s); using OpenCV fallback", exc)

        if self._mp_detector is None:
            haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
            cascade_path = Path(haar_dir) / "haarcascade_frontalface_default.xml" if haar_dir else Path()
            if cascade_path.is_file():
                self._cascade = cv2.CascadeClassifier(str(cascade_path))
                self.backend = "opencv-haar"
            else:
                logger.error(
                    "No face detector available. Download the MediaPipe model with "
                    "`python scripts/download_models.py`."
                )

    @property
    def available(self) -> bool:
        return self.backend != "none"

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        height, width = frame_bgr.shape[:2]
        if self._mp_detector is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            with self._lock:
                result = self._mp_detector.detect(image)
            faces = []
            for detection in result.detections:
                bbox = detection.bounding_box
                score = detection.categories[0].score if detection.categories else None
                if score is not None and score < self.min_confidence:
                    continue
                box = BoundingBox(int(bbox.origin_x), int(bbox.origin_y), int(bbox.width), int(bbox.height))
                faces.append(FaceDetection(box.clip(width, height), float(score) if score is not None else None))
            return faces
        if self._cascade is not None:
            gray = cv2.equalizeHist(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
            min_side = max(48, min(width, height) // 10)
            rects = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(min_side, min_side))
            return [FaceDetection(BoundingBox(int(x), int(y), int(w), int(h)), None) for (x, y, w, h) in rects]
        raise FaceDetectorUnavailable("No face detection backend is available.")
