"""Per-session monitor: frame-rate limiting, scheduled identity checks and rule evaluation."""
from __future__ import annotations

import time

import numpy as np

from src.detection.types import FrameAnalysis
from src.proctoring.analyzer import FrameAnalyzer, identity_from_result
from src.proctoring.events import DetectedEvent
from src.proctoring.rules import FrameObservation, RuleConfig, RuleEngine, live_status


def observation_from_analysis(analysis: FrameAnalysis, timestamp: float) -> FrameObservation:
    pose = analysis.head_pose
    return FrameObservation(
        timestamp=timestamp,
        face_count=analysis.face_count,
        face_confidences=[f.confidence for f in analysis.faces if f.confidence is not None],
        head_direction=pose.direction if pose else None,
        head_yaw=round(pose.yaw, 1) if pose else None,
        head_pitch=round(pose.pitch, 1) if pose else None,
        objects=[(o.label, o.confidence) for o in analysis.objects],
        **identity_from_result(analysis.identity),
    )


class ProctoringMonitor:
    def __init__(
        self,
        analyzer: FrameAnalyzer,
        rule_config: RuleConfig,
        reference_embedding: np.ndarray | None = None,
        max_fps: float = 2.0,
        identity_interval_seconds: float = 10.0,
        clock=time.time,
    ):
        self.analyzer = analyzer
        self.rules = RuleEngine(rule_config)
        self.reference_embedding = reference_embedding
        self.min_interval = 1.0 / max_fps if max_fps > 0 else 0.0
        self.identity_interval = identity_interval_seconds
        self.clock = clock
        self._last_frame_at: float | None = None
        self._last_identity_at: float | None = None
        self.frames_processed = 0
        self.frames_dropped = 0

    def should_process(self, now: float | None = None) -> bool:
        now = self.clock() if now is None else now
        if self._last_frame_at is not None and now - self._last_frame_at < self.min_interval:
            self.frames_dropped += 1
            return False
        return True

    def process(self, frame: np.ndarray, now: float | None = None) -> tuple[FrameAnalysis, list[DetectedEvent], dict]:
        now = self.clock() if now is None else now
        self._last_frame_at = now
        check_identity = self.reference_embedding is not None and (
            self._last_identity_at is None or now - self._last_identity_at >= self.identity_interval
        )
        analysis = self.analyzer.analyze(frame, self.reference_embedding, check_identity)
        if analysis.identity is not None:
            self._last_identity_at = now
        observation = observation_from_analysis(analysis, now)
        events = self.rules.process(observation)
        self.frames_processed += 1
        return analysis, events, live_status(observation)
