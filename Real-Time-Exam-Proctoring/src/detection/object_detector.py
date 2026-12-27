"""Prohibited object detection with Ultralytics YOLO (COCO classes)."""
from __future__ import annotations

import logging
import threading

import numpy as np

from src.detection.types import BoundingBox, ObjectDetection

logger = logging.getLogger(__name__)


class ObjectDetector:
    def __init__(self, model_path: str, confidence: float = 0.5, prohibited_labels: list[str] | None = None):
        from ultralytics import YOLO  # heavy import, keep lazy

        self.model = YOLO(model_path)  # downloads official weights on first use if missing
        self.confidence = confidence
        names = self.model.names  # {id: label}
        wanted = {label.lower() for label in (prohibited_labels or ["cell phone"])}
        self.class_ids = [cid for cid, label in names.items() if label.lower() in wanted]
        unknown = wanted - {label.lower() for label in names.values()}
        if unknown:
            logger.warning("Prohibited labels not known to the model and ignored: %s", sorted(unknown))
        self._lock = threading.Lock()

    def detect(self, frame_bgr: np.ndarray) -> list[ObjectDetection]:
        if not self.class_ids:
            return []
        with self._lock:
            results = self.model.predict(
                frame_bgr, conf=self.confidence, classes=self.class_ids, verbose=False, imgsz=640
            )
        detections: list[ObjectDetection] = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                label = result.names[int(box.cls[0])]
                detections.append(
                    ObjectDetection(label, float(box.conf[0]), BoundingBox(x1, y1, x2 - x1, y2 - y1))
                )
        return detections
