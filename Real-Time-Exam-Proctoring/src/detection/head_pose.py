"""Head pose and horizontal gaze estimation from MediaPipe face landmarks.

Pose is recovered with ``cv2.solvePnP`` from six stable landmarks and a generic
3D face model. Results are approximate (a few degrees) and are only used for
*sustained* direction alerts; a glance away is normal behaviour and never an alert
on its own.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from src.detection.types import HeadDirection, HeadPose

logger = logging.getLogger(__name__)

# Generic face model in camera convention (x right, y down, z away from camera), millimetres.
# Order matches LANDMARK_IDS below.
MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),  # nose tip
        (0.0, 63.6, 12.5),  # chin
        (-43.3, -32.7, 26.0),  # eye outer corner on the image-left side
        (43.3, -32.7, 26.0),  # eye outer corner on the image-right side
        (-28.9, 28.9, 24.1),  # mouth corner, image-left
        (28.9, 28.9, 24.1),  # mouth corner, image-right
    ],
    dtype=np.float64,
)
# MediaPipe Face Mesh indices: nose tip, chin, eye corners, mouth corners.
LANDMARK_IDS = [1, 152, 33, 263, 61, 291]
# Iris centres and eye corners (available with the 478-point landmarker).
LEFT_IRIS, RIGHT_IRIS = 468, 473
LEFT_EYE_CORNERS, RIGHT_EYE_CORNERS = (33, 133), (362, 263)


def camera_matrix(width: int, height: int) -> np.ndarray:
    focal = float(width)  # reasonable approximation for webcams
    return np.array([[focal, 0, width / 2.0], [0, focal, height / 2.0], [0, 0, 1]], dtype=np.float64)


def rotation_to_angles(rotation: np.ndarray) -> tuple[float, float, float]:
    """Return (yaw, pitch, roll) in degrees using the student's point of view.

    yaw > 0: student turned to their own left (nose moves to image right in a raw,
    unmirrored webcam frame). pitch > 0: student looks up.
    """
    angles, *_ = cv2.RQDecomp3x3(rotation)
    pitch_x, yaw_y, roll_z = (float(a) for a in angles)
    # Normalise to [-90, 90] for pitch, which can wrap to +/-180.
    if pitch_x > 90:
        pitch_x -= 180
    elif pitch_x < -90:
        pitch_x += 180
    # In camera coordinates (y down) a positive rotation about y turns the face to the
    # student's right and a positive rotation about x tilts it down, so flip both signs.
    return -yaw_y, -pitch_x, roll_z


def estimate_pose_from_points(image_points: np.ndarray, width: int, height: int) -> tuple[float, float, float] | None:
    ok, rvec, _tvec = cv2.solvePnP(
        MODEL_POINTS,
        np.asarray(image_points, dtype=np.float64),
        camera_matrix(width, height),
        np.zeros((4, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    return rotation_to_angles(rotation)


def classify_direction(
    yaw: float,
    pitch: float,
    yaw_threshold: float = 25.0,
    pitch_up_threshold: float = 20.0,
    pitch_down_threshold: float = 28.0,
) -> HeadDirection:
    """Map angles to a coarse direction. The larger normalised deviation wins."""
    yaw_score = abs(yaw) / yaw_threshold
    pitch_score = (pitch / pitch_up_threshold) if pitch > 0 else (-pitch / pitch_down_threshold)
    if max(yaw_score, pitch_score) < 1.0:
        return HeadDirection.CENTER
    if yaw_score >= pitch_score:
        return HeadDirection.LEFT if yaw > 0 else HeadDirection.RIGHT
    return HeadDirection.UP if pitch > 0 else HeadDirection.DOWN


def horizontal_gaze_ratio(landmarks: list[tuple[float, float]]) -> float | None:
    """Average iris position between the eye corners (0..1, image space)."""
    if len(landmarks) <= RIGHT_IRIS:
        return None
    ratios = []
    for iris, (a, b) in ((LEFT_IRIS, LEFT_EYE_CORNERS), (RIGHT_IRIS, RIGHT_EYE_CORNERS)):
        x_min, x_max = sorted((landmarks[a][0], landmarks[b][0]))
        span = x_max - x_min
        if span <= 1e-6:
            continue
        ratios.append((landmarks[iris][0] - x_min) / span)
    if not ratios:
        return None
    return float(np.clip(np.mean(ratios), 0.0, 1.0))


class HeadPoseEstimator:
    def __init__(
        self,
        model_path: str | Path,
        yaw_threshold: float = 25.0,
        pitch_up_threshold: float = 20.0,
        pitch_down_threshold: float = 28.0,
    ):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Face landmarker model not found at {model_path}. Run `python scripts/download_models.py`."
            )
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._lock = threading.Lock()
        self.yaw_threshold = yaw_threshold
        self.pitch_up_threshold = pitch_up_threshold
        self.pitch_down_threshold = pitch_down_threshold

    def estimate(self, frame_bgr: np.ndarray) -> HeadPose | None:
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return None
        landmarks = [(lm.x * width, lm.y * height) for lm in result.face_landmarks[0]]
        image_points = np.array([landmarks[i] for i in LANDMARK_IDS], dtype=np.float64)
        angles = estimate_pose_from_points(image_points, width, height)
        if angles is None:
            return None
        yaw, pitch, roll = angles
        direction = classify_direction(
            yaw, pitch, self.yaw_threshold, self.pitch_up_threshold, self.pitch_down_threshold
        )
        return HeadPose(yaw, pitch, roll, direction, horizontal_gaze_ratio(landmarks))
