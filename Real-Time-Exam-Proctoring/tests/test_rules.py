from src.detection.types import HeadDirection
from src.proctoring.events import EventType, Severity
from src.proctoring.rules import FrameObservation, RuleConfig, RuleEngine, live_status


def run(engine, frames):
    events = []
    for obs in frames:
        events.extend(engine.process(obs))
    return events


def obs(t, faces=1, **kw):
    return FrameObservation(timestamp=t, face_count=faces, **kw)


def types(events):
    return [e.event_type for e in events]


def test_brief_absence_does_not_raise_event():
    engine = RuleEngine(RuleConfig(face_not_visible_seconds=3))
    events = run(engine, [obs(0), obs(0.5, faces=0), obs(1.0, faces=0), obs(2.0, faces=0), obs(2.5)])
    assert events == []


def test_absence_escalates_once_per_episode():
    engine = RuleEngine(RuleConfig(face_not_visible_seconds=3, left_camera_seconds=10, grace_seconds=1))
    frames = [obs(t * 0.5, faces=0) for t in range(0, 25)]  # 0..12 s without a face
    events = run(engine, frames)
    assert types(events) == [EventType.FACE_NOT_VISIBLE, EventType.STUDENT_LEFT_CAMERA]
    assert events[0].duration_seconds >= 3
    assert events[1].severity == Severity.HIGH


def test_grace_period_bridges_detector_dropouts():
    engine = RuleEngine(RuleConfig(multiple_faces_seconds=2, grace_seconds=1))
    frames = [obs(0, faces=2), obs(0.5, faces=2), obs(1.0, faces=1), obs(1.5, faces=2), obs(2.1, faces=2)]
    events = run(engine, frames)
    assert types(events) == [EventType.MULTIPLE_FACES]


def test_condition_resets_after_grace_expires():
    engine = RuleEngine(RuleConfig(multiple_faces_seconds=2, grace_seconds=0.5))
    frames = [obs(0, faces=2), obs(1.5, faces=2), obs(2.5, faces=1), obs(3.5, faces=2), obs(4.0, faces=2)]
    assert run(engine, frames) == []


def test_cooldown_suppresses_repeat_episodes():
    cfg = RuleConfig(multiple_faces_seconds=1, grace_seconds=0, cooldown_seconds=30)
    engine = RuleEngine(cfg)
    first = [obs(0, faces=2), obs(1.2, faces=2), obs(2, faces=1)]
    second = [obs(5, faces=2), obs(6.5, faces=2), obs(7, faces=1)]
    third = [obs(40, faces=2), obs(41.5, faces=2)]
    assert len(run(engine, first)) == 1
    assert run(engine, second) == []
    assert len(run(engine, third)) == 1


def test_head_direction_requires_sustained_turn():
    engine = RuleEngine(RuleConfig(head_direction_seconds=5, grace_seconds=0.5))
    glance = [obs(t, head_direction=HeadDirection.LEFT) for t in (0, 1, 2)] + [obs(3, head_direction=HeadDirection.CENTER)]
    assert run(engine, glance) == []
    sustained = [obs(10 + t * 0.5, head_direction=HeadDirection.DOWN) for t in range(12)]
    events = run(engine, sustained)
    assert types(events) == [EventType.HEAD_DIRECTION_ALERT]
    assert events[0].details["direction"] == "DOWN"
    assert events[0].severity == Severity.LOW


def test_head_direction_ignored_with_multiple_faces():
    engine = RuleEngine(RuleConfig(head_direction_seconds=1, multiple_faces_seconds=100))
    frames = [obs(t, faces=2, head_direction=HeadDirection.LEFT) for t in range(5)]
    assert run(engine, frames) == []


def test_phone_needs_persistence_across_frames():
    engine = RuleEngine(RuleConfig(object_window_frames=5, object_min_hits=3))
    flicker = [obs(0, objects=[("cell phone", 0.6)]), obs(1), obs(2), obs(3), obs(4, objects=[("cell phone", 0.6)])]
    assert run(engine, flicker) == []
    engine = RuleEngine(RuleConfig(object_window_frames=5, object_min_hits=3))
    steady = [obs(10 + t, objects=[("cell phone", 0.7 + t / 100)]) for t in range(3)]
    events = run(engine, steady)
    assert types(events) == [EventType.PHONE_DETECTED]
    assert abs(events[0].confidence - 0.72) < 1e-9


def test_other_prohibited_object():
    engine = RuleEngine(RuleConfig(object_window_frames=3, object_min_hits=2))
    events = run(engine, [obs(0, objects=[("book", 0.8)]), obs(1, objects=[("book", 0.9)])])
    assert types(events) == [EventType.PROHIBITED_OBJECT]
    assert events[0].details["label"] == "book"


def identity(t, verified, distance=0.5):
    return obs(t, identity_checked=True, identity_verified=verified, identity_distance=distance,
               identity_confidence=0.8)


def test_identity_mismatch_requires_consecutive_failures():
    engine = RuleEngine(RuleConfig(identity_mismatch_consecutive=2))
    assert run(engine, [identity(0, False), identity(10, True), identity(20, False)]) == []
    events = run(engine, [identity(30, False)])
    assert types(events) == [EventType.IDENTITY_MISMATCH]
    assert events[0].confidence == 0.8


def test_identity_check_without_face_is_ignored():
    engine = RuleEngine(RuleConfig(identity_mismatch_consecutive=1))
    assert run(engine, [obs(0, identity_checked=True, identity_verified=None)]) == []


def test_live_status_messages():
    assert live_status(obs(0))["level"] == "OK"
    warning = live_status(obs(0, faces=0))
    assert warning["level"] == "WARNING" and warning["messages"]


def test_invalid_config_rejected():
    import pytest

    with pytest.raises(ValueError):
        RuleConfig(face_not_visible_seconds=10, left_camera_seconds=5)
    with pytest.raises(ValueError):
        RuleConfig(object_window_frames=3, object_min_hits=4)
