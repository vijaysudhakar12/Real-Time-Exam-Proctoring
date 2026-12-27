"""Check face registration step by step, without Streamlit, the API or the database.

Usage (from the project folder):
    uv run python scripts/test_face_registration.py                 # takes a photo with your webcam
    uv run python scripts/test_face_registration.py photo1.jpg ...  # or test your own image files

Each step prints PASS or FAIL, so you can see exactly where "no face found" comes from.
Debug images are saved in data/raw/debug/ (face boxes and the cropped face).
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

DEBUG_DIR = ROOT / "data" / "raw" / "debug"
results: list[tuple[str, bool, str]] = []


def step(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    return ok


def capture_from_webcam() -> list[tuple[str, np.ndarray]]:
    print("\nOpening webcam. Look straight at the camera in good light...")
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        step("Webcam opens", False, "Could not open camera 0. Close other apps using it, or pass image files instead.")
        return []
    frame = None
    for _ in range(30):  # let auto-exposure settle
        ok, grabbed = cap.read()
        if ok:
            frame = grabbed
        time.sleep(0.05)
    cap.release()
    if frame is None:
        step("Webcam opens", False, "Camera opened but gave no frames.")
        return []
    step("Webcam opens", True, f"frame {frame.shape[1]}x{frame.shape[0]}")
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DEBUG_DIR / "webcam_capture.jpg"), frame)
    return [("webcam_capture", frame)]


def load_images(paths: list[str]) -> list[tuple[str, np.ndarray]]:
    images = []
    for p in paths:
        frame = cv2.imread(p)
        if frame is None:
            step(f"Read image {p}", False, "OpenCV could not read this file")
        else:
            step(f"Read image {p}", True, f"{frame.shape[1]}x{frame.shape[0]}")
            images.append((Path(p).stem, frame))
    return images


def main() -> int:
    from config import settings

    print("Project folder:", ROOT)
    print(f"OpenCV {cv2.__version__}\n")

    # 1. Model files ---------------------------------------------------------
    detector_model = Path(settings.FACE_DETECTOR_MODEL)
    landmark_model = Path(settings.FACE_LANDMARKER_MODEL)
    step("MediaPipe face detector model file", detector_model.is_file() and detector_model.stat().st_size > 10_000,
         str(detector_model) if detector_model.is_file() else f"MISSING: {detector_model}")
    step("MediaPipe landmark model file", landmark_model.is_file() and landmark_model.stat().st_size > 10_000,
         str(landmark_model) if landmark_model.is_file() else f"MISSING: {landmark_model}")
    haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    haar = Path(haar_dir) / "haarcascade_frontalface_default.xml" if haar_dir else None
    step("OpenCV Haar cascade file", bool(haar and haar.is_file()),
         str(haar) if haar and haar.is_file() else "missing in this OpenCV build (this breaks DeepFace's 'opencv' detector)")

    # 2. Images --------------------------------------------------------------
    images = load_images(sys.argv[1:]) if len(sys.argv) > 1 else capture_from_webcam()
    if not images:
        return summary()

    # 3. Face detection ------------------------------------------------------
    from src.detection.face_detector import FaceDetector
    from src.recognition.face_recognizer import crop_face

    detector = None
    try:
        detector = FaceDetector(settings.FACE_DETECTOR_MODEL, settings.FACE_DETECTION_CONFIDENCE)
        step("Face detector starts", detector.available, f"backend = {detector.backend}")
    except Exception as exc:
        step("Face detector starts", False, f"{type(exc).__name__}: {exc}")

    faces_by_image: dict[str, list] = {}
    if detector and detector.available:
        for name, frame in images:
            try:
                faces = detector.detect(frame)
            except Exception as exc:
                step(f"Detect face in {name}", False, f"{type(exc).__name__}: {exc}")
                continue
            faces_by_image[name] = faces
            detail = ", ".join(f"box={f.box.x},{f.box.y},{f.box.width}x{f.box.height} conf={f.confidence}" for f in faces)
            step(f"Detect face in {name}", len(faces) == 1, f"{len(faces)} face(s) {detail}")
            debug = frame.copy()
            for f in faces:
                b = f.box
                cv2.rectangle(debug, (b.x, b.y), (b.x + b.width, b.y + b.height), (0, 200, 0), 3)
            DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(DEBUG_DIR / f"{name}_boxes.jpg"), debug)
            if faces:
                crop = crop_face(frame, max(faces, key=lambda f: f.box.area).box)
                cv2.imwrite(str(DEBUG_DIR / f"{name}_crop.jpg"), crop)
    else:
        print("      Skipping detection checks: no working face detector.")

    # 4. DeepFace on its own -------------------------------------------------
    print("\nLoading DeepFace (the first run downloads weights and can take a minute)...")
    deepface = None
    try:
        from deepface import DeepFace

        DeepFace.build_model(settings.FACE_RECOGNITION_MODEL)
        deepface = DeepFace
        step(f"DeepFace model {settings.FACE_RECOGNITION_MODEL} loads", True)
    except Exception as exc:
        step(f"DeepFace model {settings.FACE_RECOGNITION_MODEL} loads", False, f"{type(exc).__name__}: {exc}")
        traceback.print_exc()

    if deepface is not None:
        name, frame = images[0]
        # 4a. DeepFace finding the face itself (what the first version of the project did)
        try:
            reps = deepface.represent(img_path=frame, model_name=settings.FACE_RECOGNITION_MODEL,
                                      detector_backend="opencv", enforce_detection=True)
            step("DeepFace with its own 'opencv' detector", True, f"{len(reps)} face(s), vector size {len(reps[0]['embedding'])}")
        except Exception as exc:
            step("DeepFace with its own 'opencv' detector", False, f"{type(exc).__name__}: {exc}")
        # 4b. DeepFace on a crop from our detector (what the fixed project does)
        faces = faces_by_image.get(name) or []
        if faces:
            crop = crop_face(frame, max(faces, key=lambda f: f.box.area).box)
            try:
                reps = deepface.represent(img_path=crop, model_name=settings.FACE_RECOGNITION_MODEL,
                                          detector_backend="skip", enforce_detection=False, align=False)
                step("DeepFace on the cropped face (skip detector)", True, f"vector size {len(reps[0]['embedding'])}")
            except Exception as exc:
                step("DeepFace on the cropped face (skip detector)", False, f"{type(exc).__name__}: {exc}")
                traceback.print_exc()

    # 5. The project's own recogniser, exactly as registration uses it -------
    if deepface is not None and detector and detector.available:
        from src.recognition.face_recognizer import FaceRecognizer, cosine_distance

        vectors = []
        try:
            recognizer = FaceRecognizer(settings.FACE_RECOGNITION_MODEL, settings.FACE_RECOGNITION_DETECTOR,
                                        settings.FACE_MATCH_THRESHOLD, face_detector=detector)
            for name, frame in images:
                try:
                    vectors.append(recognizer.embed(frame))
                    step(f"Project FaceRecognizer.embed({name})", True)
                except Exception as exc:
                    step(f"Project FaceRecognizer.embed({name})", False, f"{type(exc).__name__}: {exc}")
        except Exception as exc:
            step("Project FaceRecognizer starts", False, f"{type(exc).__name__}: {exc}")
        if len(vectors) >= 2:
            for i in range(1, len(vectors)):
                d = cosine_distance(vectors[0], vectors[i])
                step(f"Image 1 vs image {i + 1} look like the same person", d <= settings.FACE_MATCH_THRESHOLD,
                     f"distance {d:.3f} (threshold {settings.FACE_MATCH_THRESHOLD})")
    return summary()


def summary() -> int:
    failed = [r for r in results if not r[1]]
    print("\n" + "=" * 60)
    if not failed:
        print("All steps passed. Face registration should work in the app.")
        print("If the app still fails, restart `uv run python main.py api` so it loads the latest code.")
        return 0
    print(f"{len(failed)} step(s) failed. First failure: {failed[0][0]}")
    hints = {
        "MediaPipe face detector model file": "Run: uv run python scripts/download_models.py",
        "MediaPipe landmark model file": "Run: uv run python scripts/download_models.py",
        "Face detector starts": "The MediaPipe model is missing or broken. Run scripts/download_models.py.",
        "OpenCV Haar cascade file": "Not fatal if MediaPipe works. It only matters for DeepFace's own 'opencv' detector.",
    }
    for name, _, _ in failed:
        for key, hint in hints.items():
            if name.startswith(key):
                print(f"  - {name}: {hint}")
    print("Copy this whole output and paste it in the chat.")
    return 1


if __name__ == "__main__":
    sys.exit(main())