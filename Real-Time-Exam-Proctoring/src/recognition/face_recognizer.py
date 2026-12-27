"""Face embedding and identity verification with DeepFace.

Embeddings are L2-normalised and compared with cosine distance. The decision
threshold is configurable (``FACE_MATCH_THRESHOLD``) because the right value
depends on the model, cameras and lighting; validate it on your own data.
"""
from __future__ import annotations

import logging
import threading

import numpy as np

from src.detection.types import VerificationResult

logger = logging.getLogger(__name__)


class FaceNotFoundError(ValueError):
    """No usable face was found in the image."""


class MultipleFacesError(ValueError):
    """More than one face was found where exactly one is required."""


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("Cannot normalise a zero vector.")
    return vector / norm


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a, b = l2_normalize(a), l2_normalize(b)
    if a.shape != b.shape:
        raise ValueError(f"Embedding shapes differ: {a.shape} vs {b.shape}")
    return float(1.0 - np.dot(a, b))


def build_reference_embedding(embeddings: list[np.ndarray]) -> np.ndarray:
    """Average several normalised embeddings into one reference template."""
    if not embeddings:
        raise ValueError("At least one embedding is required.")
    stacked = np.stack([l2_normalize(e) for e in embeddings])
    return l2_normalize(stacked.mean(axis=0))


def verify_embeddings(live: np.ndarray, reference: np.ndarray, threshold: float) -> VerificationResult:
    distance = cosine_distance(live, reference)
    verified = distance <= threshold
    # Confidence in the verdict grows with distance from the threshold.
    margin = abs(distance - threshold) / threshold
    confidence = float(np.clip(0.5 + margin / 2.0, 0.5, 1.0))
    return VerificationResult(round(distance, 4), threshold, verified, round(confidence, 3))


def crop_face(frame_bgr: np.ndarray, box, margin: float = 0.25) -> np.ndarray:
    """Crop a face box with extra margin so the recognition model sees the whole face."""
    height, width = frame_bgr.shape[:2]
    mx, my = int(box.width * margin), int(box.height * margin)
    x0, y0 = max(0, box.x - mx), max(0, box.y - my)
    x1, y1 = min(width, box.x + box.width + mx), min(height, box.y + box.height + my)
    return frame_bgr[y0:y1, x0:x1]


class FaceRecognizer:
    """DeepFace embeddings.

    Faces are located with the project's own face detector (MediaPipe Tasks), and only
    the cropped face is passed to DeepFace with ``detector_backend="skip"``. This avoids
    DeepFace's OpenCV Haar backend, whose cascade files are missing from some OpenCV builds.
    """

    MIN_FACE_PIXELS = 40

    def __init__(self, model_name: str = "Facenet512", detector_backend: str = "opencv", threshold: float = 0.30,
                 face_detector=None):
        from deepface import DeepFace  # heavy import (TensorFlow), keep lazy

        self._deepface = DeepFace
        self.model_name = model_name
        self.detector_backend = detector_backend
        self.threshold = threshold
        self.face_detector = face_detector
        self._lock = threading.Lock()
        # Build the model once so the first live check is not slow.
        self._deepface.build_model(model_name)

    def _represent(self, image: np.ndarray, detector_backend: str, enforce_detection: bool) -> list[dict]:
        with self._lock:
            return self._deepface.represent(
                img_path=image,
                model_name=self.model_name,
                detector_backend=detector_backend,
                enforce_detection=enforce_detection,
                align=detector_backend != "skip",
            )

    def embed(self, frame_bgr: np.ndarray, require_single_face: bool = True) -> np.ndarray:
        if self.face_detector is not None and getattr(self.face_detector, "available", False):
            faces = self.face_detector.detect(frame_bgr)
            if not faces:
                raise FaceNotFoundError("No face could be detected in the image.")
            if require_single_face and len(faces) > 1:
                raise MultipleFacesError("More than one face is visible. Only the student should be in view.")
            face = max(faces, key=lambda f: f.box.area)
            crop = crop_face(frame_bgr, face.box)
            if crop.size == 0 or min(crop.shape[:2]) < self.MIN_FACE_PIXELS:
                raise FaceNotFoundError("The face is too small. Move closer to the camera.")
            representations = self._represent(crop, "skip", enforce_detection=False)
            return l2_normalize(np.asarray(representations[0]["embedding"], dtype=np.float32))

        # Fallback: let DeepFace find the face itself.
        logger.warning("Project face detector unavailable; using DeepFace backend %r", self.detector_backend)
        try:
            representations = self._represent(frame_bgr, self.detector_backend, enforce_detection=True)
        except ValueError as exc:
            if "face could not be detected" in str(exc).lower():
                raise FaceNotFoundError("No face could be detected in the image.") from exc
            raise RuntimeError(f"Face recognition failed: {exc}") from exc
        if not representations:
            raise FaceNotFoundError("No face could be detected in the image.")
        if require_single_face and len(representations) > 1:
            raise MultipleFacesError("More than one face is visible. Only the student should be in view.")
        best = max(
            representations,
            key=lambda r: r.get("facial_area", {}).get("w", 0) * r.get("facial_area", {}).get("h", 0),
        )
        return l2_normalize(np.asarray(best["embedding"], dtype=np.float32))

    def verify(self, frame_bgr: np.ndarray, reference: np.ndarray) -> VerificationResult:
        return verify_embeddings(self.embed(frame_bgr), reference, self.threshold)
