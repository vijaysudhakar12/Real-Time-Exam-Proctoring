"""Runs the available detectors on a frame and returns a FrameAnalysis."""
from __future__ import annotations

import logging
import time
from typing import Protocol

import numpy as np

from src.detection.types import FaceDetection, FrameAnalysis, HeadPose, ObjectDetection
from src.detection.types import VerificationResult
from src.recognition.face_recognizer import FaceNotFoundError, MultipleFacesError, verify_embeddings

logger = logging.getLogger(__name__)


class SupportsFaces(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]: ...


class SupportsHeadPose(Protocol):
    def estimate(self, frame_bgr: np.ndarray) -> HeadPose | None: ...


class SupportsObjects(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> list[ObjectDetection]: ...


class SupportsEmbedding(Protocol):
    threshold: float

    def embed(self, frame_bgr: np.ndarray, require_single_face: bool = True) -> np.ndarray: ...


class FrameAnalyzer:
    def __init__(
        self,
        face_detector: SupportsFaces,
        head_pose: SupportsHeadPose | None = None,
        object_detector: SupportsObjects | None = None,
        recognizer: SupportsEmbedding | None = None,
    ):
        self.face_detector = face_detector
        self.head_pose = head_pose
        self.object_detector = object_detector
        self.recognizer = recognizer

    def analyze(
        self,
        frame: np.ndarray,
        reference_embedding: np.ndarray | None = None,
        check_identity: bool = False,
    ) -> FrameAnalysis:
        started = time.perf_counter()
        height, width = frame.shape[:2]
        analysis = FrameAnalysis(frame_width=width, frame_height=height)
        analysis.faces = self.face_detector.detect(frame)

        if analysis.face_count == 1 and self.head_pose is not None:
            try:
                analysis.head_pose = self.head_pose.estimate(frame)
            except Exception:  # keep monitoring even if one model fails
                logger.exception("Head pose estimation failed")
                analysis.warnings.append("head_pose_failed")

        if self.object_detector is not None:
            try:
                analysis.objects = self.object_detector.detect(frame)
            except Exception:
                logger.exception("Object detection failed")
                analysis.warnings.append("object_detection_failed")

        # Identity checks only make sense with exactly one face in view.
        if check_identity and analysis.face_count == 1 and self.recognizer is not None and reference_embedding is not None:
            try:
                live = self.recognizer.embed(frame, require_single_face=True)
                analysis.identity = verify_embeddings(live, reference_embedding, self.recognizer.threshold)
            except (FaceNotFoundError, MultipleFacesError):
                analysis.warnings.append("identity_check_skipped")
            except Exception:
                logger.exception("Identity verification failed")
                analysis.warnings.append("identity_check_failed")

        analysis.processing_ms = (time.perf_counter() - started) * 1000
        return analysis


def identity_from_result(result: VerificationResult | None) -> dict:
    if result is None:
        return {"identity_checked": False}
    return {
        "identity_checked": True,
        "identity_verified": result.verified,
        "identity_distance": result.distance,
        "identity_confidence": result.confidence,
    }
