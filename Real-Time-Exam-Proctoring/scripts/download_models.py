"""Download the model files used for detection.

DeepFace downloads its recognition weights to ~/.deepface on first use, and
Ultralytics downloads YOLO weights on first use; this script fetches them ahead
of time so the first exam does not stall.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MEDIAPIPE_MODELS = {
    ROOT / "models/face_detection/blaze_face_short_range.tflite":
        "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/"
        "blaze_face_short_range.tflite",
    ROOT / "models/face_detection/face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/"
        "face_landmarker.task",
}


def download(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 0:
        print(f"exists   {target.relative_to(ROOT)}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"download {target.relative_to(ROOT)}")
    tmp = target.with_suffix(target.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(target)


def main() -> None:
    for target, url in MEDIAPIPE_MODELS.items():
        download(url, target)

    from config import settings

    try:
        from ultralytics import YOLO

        weights = Path(settings.YOLO_MODEL)
        weights.parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(weights.name)  # downloads official weights into the working directory
        downloaded = Path(model.ckpt_path) if getattr(model, "ckpt_path", None) else Path(weights.name)
        if downloaded.exists() and downloaded.resolve() != weights.resolve():
            downloaded.replace(weights)
        print(f"ready    {weights}")
    except Exception as exc:
        print(f"YOLO weights not downloaded: {exc}")

    try:
        from deepface import DeepFace

        DeepFace.build_model(settings.FACE_RECOGNITION_MODEL)
        print(f"ready    DeepFace {settings.FACE_RECOGNITION_MODEL}")
    except Exception as exc:
        print(f"DeepFace weights not downloaded: {exc}")


if __name__ == "__main__":
    main()
