"""Lazily loaded, process-wide model singletons.

Models load on first use and each one is optional: if a dependency or model file
is missing, monitoring continues with the remaining detectors and the gap is
reported in the API status endpoint.
"""
from __future__ import annotations

import logging
import threading

from config import settings
from src.detection.face_detector import FaceDetector
from src.proctoring.analyzer import FrameAnalyzer
from src.proctoring.rules import RuleConfig

logger = logging.getLogger(__name__)

_lock = threading.RLock()  # re-entrant: one model's factory may load another
_cache: dict[str, object] = {}
_errors: dict[str, str] = {}


def _load(name: str, factory):
    with _lock:
        if name in _cache:
            return _cache[name]
        if name in _errors:
            return None
        try:
            _cache[name] = factory()
            logger.info("Loaded model: %s", name)
            return _cache[name]
        except Exception as exc:  # pragma: no cover - depends on local install
            _errors[name] = f"{type(exc).__name__}: {exc}"
            logger.warning("Model %s unavailable: %s", name, exc)
            return None


def get_face_detector() -> FaceDetector | None:
    return _load(
        "face_detector",
        lambda: FaceDetector(settings.FACE_DETECTOR_MODEL, settings.FACE_DETECTION_CONFIDENCE),
    )


def get_head_pose_estimator():
    if not settings.ENABLE_HEAD_POSE:
        return None

    def factory():
        from src.detection.head_pose import HeadPoseEstimator

        return HeadPoseEstimator(
            settings.FACE_LANDMARKER_MODEL,
            settings.HEAD_YAW_THRESHOLD,
            settings.HEAD_PITCH_UP_THRESHOLD,
            settings.HEAD_PITCH_DOWN_THRESHOLD,
        )

    return _load("head_pose", factory)


def get_object_detector():
    if not settings.ENABLE_OBJECT_DETECTION:
        return None

    def factory():
        from src.detection.object_detector import ObjectDetector

        return ObjectDetector(settings.YOLO_MODEL, settings.OBJECT_CONFIDENCE, settings.PROHIBITED_OBJECTS)

    return _load("object_detector", factory)


def get_face_recognizer():
    if not settings.ENABLE_FACE_RECOGNITION:
        return None

    def factory():
        from src.recognition.face_recognizer import FaceRecognizer

        return FaceRecognizer(
            settings.FACE_RECOGNITION_MODEL,
            settings.FACE_RECOGNITION_DETECTOR,
            settings.FACE_MATCH_THRESHOLD,
            face_detector=get_face_detector(),
        )

    return _load("face_recognizer", factory)


def build_analyzer() -> FrameAnalyzer:
    detector = get_face_detector()
    if detector is None or not detector.available:
        raise RuntimeError("Face detection is unavailable; proctoring cannot run.")
    return FrameAnalyzer(detector, get_head_pose_estimator(), get_object_detector(), get_face_recognizer())


def rule_config_from_settings() -> RuleConfig:
    return RuleConfig(
        face_not_visible_seconds=settings.FACE_NOT_VISIBLE_SECONDS,
        left_camera_seconds=settings.LEFT_CAMERA_SECONDS,
        multiple_faces_seconds=settings.MULTIPLE_FACES_SECONDS,
        head_direction_seconds=settings.HEAD_DIRECTION_SECONDS,
        grace_seconds=settings.DETECTION_GRACE_SECONDS,
        object_window_frames=settings.OBJECT_WINDOW_FRAMES,
        object_min_hits=settings.OBJECT_MIN_HITS,
        identity_mismatch_consecutive=settings.IDENTITY_MISMATCH_CONSECUTIVE,
        cooldown_seconds=settings.EVENT_COOLDOWN_SECONDS,
    )


def status() -> dict:
    return {
        "loaded": sorted(_cache),
        "unavailable": dict(_errors),
        "face_detector_backend": getattr(_cache.get("face_detector"), "backend", None),
    }


def warm_up() -> None:
    get_face_detector()
    get_head_pose_estimator()
    get_object_detector()
    get_face_recognizer()
