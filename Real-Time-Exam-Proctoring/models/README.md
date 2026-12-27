# Models

Model files are downloaded by `python scripts/download_models.py` and are git-ignored.

| Folder | File | Used for |
| --- | --- | --- |
| `face_detection/` | `blaze_face_short_range.tflite` | MediaPipe face detection |
| `face_detection/` | `face_landmarker.task` | MediaPipe 478-point landmarks for head pose and gaze |
| `object_detection/` | `yolo11n.pt` | Ultralytics YOLO (COCO) for phones and other prohibited objects |
| `face_recognition/` | (none) | DeepFace stores its weights in `~/.deepface/weights`; this folder is reserved for custom models |
