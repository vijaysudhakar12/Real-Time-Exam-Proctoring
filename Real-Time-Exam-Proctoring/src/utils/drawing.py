"""Overlay drawing for the live monitor and evidence snapshots."""
from __future__ import annotations

import cv2
import numpy as np

GREEN = (91, 125, 47)
AMBER = (11, 138, 201)
RED = (58, 56, 180)
WHITE = (255, 255, 255)


def _label(frame: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    y = max(th + 6, y)
    cv2.rectangle(frame, (x, y - th - 6), (x + tw + 6, y), color, -1)
    cv2.putText(frame, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)


def draw_analysis(frame: np.ndarray, analysis: dict) -> np.ndarray:
    """Draw boxes from a serialised FrameAnalysis dict (see FrameAnalysis.to_dict)."""
    out = frame.copy()
    face_count = analysis.get("face_count", 0)
    face_color = GREEN if face_count == 1 else RED
    identity = analysis.get("identity")
    for face in analysis.get("faces", []):
        b = face["box"]
        cv2.rectangle(out, (b["x"], b["y"]), (b["x"] + b["width"], b["y"] + b["height"]), face_color, 2)
        conf = face.get("confidence")
        text = f"face {conf:.2f}" if conf is not None else "face"
        if identity and face_count == 1:
            text += " verified" if identity["verified"] else " not verified"
        _label(out, text, b["x"], b["y"], face_color)
    for obj in analysis.get("objects", []):
        b = obj["box"]
        cv2.rectangle(out, (b["x"], b["y"]), (b["x"] + b["width"], b["y"] + b["height"]), RED, 2)
        _label(out, f"{obj['label']} {obj['confidence']:.2f}", b["x"], b["y"], RED)
    pose = analysis.get("head_pose")
    if pose:
        color = GREEN if pose["direction"] == "CENTER" else AMBER
        _label(out, f"head {pose['direction'].lower()} yaw {pose['yaw']:.0f} pitch {pose['pitch']:.0f}", 8, out.shape[0] - 8, color)
    _label(out, f"faces: {face_count}", 8, 22, face_color)
    return out


def scale_analysis(analysis: dict, target_width: int) -> dict:
    """Rescale boxes in a serialised analysis to a frame of a different width."""
    source_width = analysis.get("frame_width") or target_width
    scale = target_width / source_width
    if abs(scale - 1.0) < 1e-6:
        return analysis

    def box(b: dict) -> dict:
        return {k: int(round(v * scale)) for k, v in b.items()}

    scaled = dict(analysis)
    scaled["faces"] = [{**f, "box": box(f["box"])} for f in analysis.get("faces", [])]
    scaled["objects"] = [{**o, "box": box(o["box"])} for o in analysis.get("objects", [])]
    scaled["frame_width"] = target_width
    return scaled
