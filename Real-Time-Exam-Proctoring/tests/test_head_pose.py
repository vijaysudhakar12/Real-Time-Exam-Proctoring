import cv2
import numpy as np
import pytest

from src.detection.head_pose import (
    MODEL_POINTS,
    camera_matrix,
    classify_direction,
    estimate_pose_from_points,
    horizontal_gaze_ratio,
)
from src.detection.types import HeadDirection

W, H = 640, 480


def project(rx=0.0, ry=0.0, rz=0.0):
    a, b, c = np.radians([rx, ry, rz])
    rot_x = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rot_y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rot_z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    rvec, _ = cv2.Rodrigues(rot_x @ rot_y @ rot_z)
    points, _ = cv2.projectPoints(MODEL_POINTS, rvec, np.array([0, 0, 600.0]), camera_matrix(W, H), np.zeros((4, 1)))
    return points.reshape(-1, 2)


def test_frontal_face_is_centered():
    yaw, pitch, _ = estimate_pose_from_points(project(), W, H)
    assert abs(yaw) < 1 and abs(pitch) < 1
    assert classify_direction(yaw, pitch) == HeadDirection.CENTER


@pytest.mark.parametrize("ry, expected", [(-35, HeadDirection.LEFT), (35, HeadDirection.RIGHT)])
def test_yaw_maps_to_student_perspective(ry, expected):
    # A rotation of -ry about the camera y axis moves the nose to image right in a raw
    # (unmirrored) frame, which happens when the student turns to their own left.
    points = project(ry=ry)
    yaw, pitch, _ = estimate_pose_from_points(points, W, H)
    assert abs(abs(yaw) - 35) < 2
    assert classify_direction(yaw, pitch) == expected


def test_pitch_up_and_down():
    yaw, pitch, _ = estimate_pose_from_points(project(rx=-30), W, H)
    assert pitch > 25 and classify_direction(yaw, pitch) == HeadDirection.UP
    yaw, pitch, _ = estimate_pose_from_points(project(rx=35), W, H)
    assert pitch < -30 and classify_direction(yaw, pitch) == HeadDirection.DOWN


def test_small_movements_stay_centered():
    yaw, pitch, _ = estimate_pose_from_points(project(rx=8, ry=12), W, H)
    assert classify_direction(yaw, pitch) == HeadDirection.CENTER


def test_classify_prefers_larger_normalised_deviation():
    assert classify_direction(30, 22, yaw_threshold=25, pitch_up_threshold=20) == HeadDirection.LEFT
    assert classify_direction(26, 35, yaw_threshold=25, pitch_up_threshold=20) == HeadDirection.UP


def test_gaze_ratio_centered():
    landmarks = [(0.0, 0.0)] * 478
    landmarks[33], landmarks[133], landmarks[468] = (100.0, 0.0), (140.0, 0.0), (120.0, 0.0)
    landmarks[362], landmarks[263], landmarks[473] = (180.0, 0.0), (220.0, 0.0), (200.0, 0.0)
    assert horizontal_gaze_ratio(landmarks) == pytest.approx(0.5)
    assert horizontal_gaze_ratio(landmarks[:400]) is None
