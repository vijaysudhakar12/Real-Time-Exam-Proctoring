import numpy as np
import pytest

from src.detection.types import HeadDirection
from src.proctoring.analyzer import FrameAnalyzer
from src.proctoring.events import EventType, Severity
from src.proctoring.monitor import ProctoringMonitor
from src.proctoring.risk_scoring import EventSummary, LearnedRiskModel, heuristic_risk, session_features
from src.proctoring.rules import RuleConfig
from src.recognition.face_recognizer import build_reference_embedding, cosine_distance, verify_embeddings
from tests.fakes import BRIGHT, FakeFaceDetector, FakeHeadPose, FakeObjects, FakeRecognizer, image


def test_cosine_distance_basics():
    a = np.array([1.0, 0.0])
    assert cosine_distance(a, a) == pytest.approx(0.0)
    assert cosine_distance(a, np.array([0.0, 1.0])) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cosine_distance(a, np.array([1.0, 0.0, 0.0]))


def test_reference_embedding_is_normalised_mean():
    ref = build_reference_embedding([np.array([2.0, 0.0]), np.array([0.0, 3.0])])
    assert np.linalg.norm(ref) == pytest.approx(1.0)
    assert ref[0] == pytest.approx(ref[1])


def test_verification_verdict_and_confidence():
    match = verify_embeddings(np.array([1.0, 0.05]), np.array([1.0, 0.0]), threshold=0.3)
    assert match.verified and 0.5 <= match.confidence <= 1.0
    mismatch = verify_embeddings(np.array([0.0, 1.0]), np.array([1.0, 0.0]), threshold=0.3)
    assert not mismatch.verified and mismatch.confidence == 1.0


def make_monitor(detector=None, head=None, objects=None, reference=BRIGHT, **cfg):
    analyzer = FrameAnalyzer(detector or FakeFaceDetector(1), head or FakeHeadPose(), objects or FakeObjects(),
                             FakeRecognizer())
    clock = [0.0]
    monitor = ProctoringMonitor(analyzer, RuleConfig(**cfg), reference, max_fps=2, identity_interval_seconds=10,
                                clock=lambda: clock[0])
    return monitor, clock


def test_monitor_throttles_frames():
    monitor, clock = make_monitor()
    assert monitor.should_process()
    monitor.process(image())
    clock[0] = 0.2
    assert not monitor.should_process()
    clock[0] = 0.6
    assert monitor.should_process()


def test_monitor_schedules_identity_checks():
    monitor, clock = make_monitor()
    analysis, _, _ = monitor.process(image(), now=0)
    assert analysis.identity is not None and analysis.identity.verified
    analysis, _, _ = monitor.process(image(), now=5)
    assert analysis.identity is None
    analysis, _, _ = monitor.process(image(), now=10.5)
    assert analysis.identity is not None


def test_monitor_detects_impostor():
    monitor, _ = make_monitor(identity_mismatch_consecutive=2)
    events = []
    for t in (0, 10, 20):
        events += monitor.process(image(30), now=t)[1]  # dark image = different person
    assert [e.event_type for e in events] == [EventType.IDENTITY_MISMATCH]


def test_monitor_skips_identity_with_two_faces():
    monitor, _ = make_monitor(detector=FakeFaceDetector(2))
    analysis, _, status = monitor.process(image(30), now=0)
    assert analysis.identity is None
    assert status["level"] == "WARNING"


def test_monitor_end_to_end_phone_and_head():
    monitor, _ = make_monitor(head=FakeHeadPose(HeadDirection.RIGHT), objects=FakeObjects(["cell phone"]),
                              head_direction_seconds=2, object_min_hits=2, object_window_frames=3)
    events = []
    for t in range(5):
        events += monitor.process(image(), now=float(t))[1]
    kinds = {e.event_type for e in events}
    assert kinds == {EventType.PHONE_DETECTED, EventType.HEAD_DIRECTION_ALERT}


def test_heuristic_risk_ignores_dismissed_and_saturates():
    events = [EventSummary(EventType.PHONE_DETECTED, Severity.HIGH)] * 3
    dismissed = [EventSummary(EventType.PHONE_DETECTED, Severity.HIGH, dismissed=True)] * 3
    assert heuristic_risk(dismissed) == 0
    assert 0 < heuristic_risk(events) < 3 * 20
    assert heuristic_risk([EventSummary(EventType.IDENTITY_MISMATCH, Severity.HIGH)] * 50) == 100


def test_learned_risk_model_needs_enough_labels():
    rng = np.random.default_rng(1)
    model = LearnedRiskModel()
    assert not model.fit(np.zeros((5, 9)), np.zeros(5))
    features, labels = [], []
    for i in range(40):
        confirmed = i % 2 == 0
        count = rng.integers(2, 5) if confirmed else rng.integers(0, 2)
        summaries = [EventSummary(EventType.PHONE_DETECTED, Severity.HIGH)] * int(count)
        features.append(session_features(summaries))
        labels.append(int(confirmed))
    assert model.fit(np.array(features), np.array(labels))
    high = model.predict(session_features([EventSummary(EventType.PHONE_DETECTED, Severity.HIGH)] * 4))[0]
    low = model.predict(session_features([]))[0]
    assert high > low
