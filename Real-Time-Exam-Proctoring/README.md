# Real-Time Online Exam Proctoring System

An AI-assisted online examination platform. Students register, enrol their face, and sit timed exams while their webcam is analysed in real time. The system flags situations that may need attention (no face, several faces, a different person, a phone, sustained head turns), and administrators review each flag with an encrypted snapshot before making any decision.

**Flags are prompts for human review, not findings of misconduct.** Computer-vision signals are noisy and can be biased by lighting, cameras, disability and appearance. The system is built so that a person always makes the call.

## Contents

- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Using the system](#using-the-system)
- [How detection works](#how-detection-works)
- [Security and privacy](#security-and-privacy)
- [Configuration](#configuration)
- [API overview](#api-overview)
- [Testing](#testing)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Troubleshooting](#troubleshooting)

## Architecture

```
Browser webcam ──WebRTC──▶ Student app (Streamlit + streamlit-webrtc)
                                │  sampled JPEG frames, ~2 fps
                                ▼  WebSocket  /api/v1/ws/proctoring/{session}
                         FastAPI backend ──▶ FrameAnalyzer
                                │              ├─ FaceDetector   (MediaPipe Tasks / OpenCV)
                                │              ├─ HeadPose       (MediaPipe landmarks + solvePnP)
                                │              ├─ ObjectDetector (YOLO, Ultralytics)
                                │              └─ FaceRecognizer (DeepFace embeddings)
                                │            RuleEngine (durations, persistence, cooldowns)
                                ▼
                         SQLite (SQLAlchemy) + encrypted evidence files
                                ▲
Admin app (Streamlit) ──REST────┘
```

| Folder | Purpose |
| --- | --- |
| `app/` | Streamlit apps: `student_dashboard.py`, `exam_interface.py`, `admin_dashboard.py`, plus the API client, webcam bridge and shared UI |
| `backend/` | FastAPI app (`main.py`), `routes/`, `schemas/` (Pydantic) and `services/` (business logic) |
| `src/authentication/` | Argon2id password hashing, JWT tokens, login throttling |
| `src/detection/` | Face detection, head pose and gaze, YOLO object detection, shared data types |
| `src/recognition/` | DeepFace embeddings, cosine-distance verification |
| `src/proctoring/` | Event vocabulary, rule engine, per-session monitor, analyzer, risk ranking, model registry |
| `src/database/` | Engine/session setup and the nine ORM models |
| `src/utils/` | Encryption, image validation, drawing, time helpers |
| `models/` | Downloaded model files (git-ignored) |
| `data/` | SQLite database, `processed/evidence/` (encrypted snapshots). `raw/` is for your own notebook test images |
| `notebooks/` | Exploration and threshold calibration for each detector |
| `tests/` | Unit tests for the rules, geometry and security helpers, and API tests with fake models |

### Database

`Students`, `FaceProfiles` (encrypted embedding, one per student), `AdminUsers`, `Exams`, `Questions`, `ExamSessions` (one per student per exam), `StudentAnswers` (one per question per session), `ProctoringEvents` (with review status and reviewer) and `ExamResults` (one per session). Foreign keys cascade on delete, and check constraints guard durations, marks, percentages and confidence values. Timestamps are stored as UTC.

## Quick start

Requires **Python 3.12** and a webcam. A GPU is optional.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py setup                 # creates .env with fresh secrets, and the database
python scripts/download_models.py    # MediaPipe, YOLO and DeepFace weights (~250 MB)
python main.py create-admin          # prompts for username, email and password
python main.py seed-demo             # optional: a published 15-minute practice exam
```

Run each of these in its own terminal:

```bash
python main.py api                   # http://localhost:8000   (API docs at /docs)
python main.py student               # http://localhost:8501
python main.py admin                 # http://localhost:8502
```

**Back up `ENCRYPTION_KEY`** from `.env` somewhere safe. If it is lost, stored face profiles and evidence can't be decrypted. If it leaks, rotate it and ask students to re-register.

Browsers only allow webcam access on `localhost` or over HTTPS. For anything beyond local testing, put the apps and API behind an HTTPS reverse proxy. If students connect from other networks, configure a TURN server in `app/webcam.py` (`RTC_CONFIGURATION`) because the default STUN server can't traverse every firewall.

## Using the system

### Students

1. **Create an account** and sign in.
2. **Face registration:** give consent, then take three photos (straight on, slightly left, slightly right). Only an encrypted numerical template is stored; the photos are discarded.
3. **Open an exam:** read the instructions and the monitoring notice, then agree to webcam monitoring.
4. **Confirm identity:** take a photo, which is compared with the registered template.
5. **Start the exam:** the timer starts and the camera preview begins streaming. A red "Camera on" indicator stays visible throughout. Answers save as you go, you can move between questions freely, and the exam submits itself when time runs out (the server enforces this even if the browser is closed).
6. **History and privacy:** view past results, change your password, delete your face profile or withdraw consent.

### Administrators

- **Overview:** students, exams, active and completed attempts, flags by type and over the last 7 days, and recent attempts.
- **Live monitoring:** every exam in progress with time left, camera connection, faces in view and current warnings. Refreshes every 5 seconds. An attempt can be ended early, with a recorded reason.
- **Review flags:** filter by status, severity, type and exam. Select a flag to see the encrypted snapshot (decrypted on demand, and every view is audit-logged), the details, and mark it confirmed or dismissed with notes.
- **Exams:** create exams; add multiple-choice, true/false and short-answer questions; publish and unpublish. Questions lock once a student has started.
- **Students:** search, view attempt history, deactivate accounts, delete face profiles, or permanently erase a student and all related data.
- **Reports:** per-exam statistics, attempt tables with a review priority, session timelines, and CSV exports of attempts and flags.
- **Data retention:** apply the retention policy on demand.

## How detection works

Each processed frame produces an observation. The **rule engine** turns observations into events using durations, sliding windows and cooldowns, so a single frame never raises a flag:

| Event | Rule (defaults) | Severity |
| --- | --- | --- |
| `FACE_NOT_VISIBLE` | No face for 3 s | Medium |
| `STUDENT_LEFT_CAMERA` | No face for 10 s (same episode escalates) | High |
| `MULTIPLE_FACES` | More than one face for 2 s | High |
| `HEAD_DIRECTION_ALERT` | Left, right, up or down held for 5 s, with a single face in view | Low |
| `PHONE_DETECTED` | Phone in 3 of the last 5 processed frames | High |
| `PROHIBITED_OBJECT` | Another listed object (book, laptop) in 3 of the last 5 frames | Medium |
| `IDENTITY_MISMATCH` | 2 consecutive failed identity checks (one every 10 s, only with exactly one face) | High |

Further safeguards:

- A **grace period** (1 s) stops brief detector dropouts from resetting a running condition.
- Each episode produces **at most one event** of each type, and a **30 s cooldown** prevents repeated alerts.
- **Head direction** uses a wider threshold for looking down (28°) than up (20°) or sideways (25°), because looking down at a desk is common. The resulting flag is low severity and its details state that it is not evidence on its own.
- **Identity** uses Facenet512 embeddings with cosine distance (default threshold 0.30). Use notebook 02 to measure false-rejection and false-acceptance rates on your own consented data, and tune `FACE_MATCH_THRESHOLD` before real use.
- Each stored event records the student, exam, session, type, timestamp, confidence (where meaningful), duration, details, severity and review status.
- The **review priority** column ranks attempts using a transparent weighted heuristic that ignores dismissed flags. Once at least 20 attempts have every flag reviewed, a scikit-learn logistic regression trained on reviewers' decisions replaces it. It only orders the review queue and never affects grades.

Models are optional at runtime: if one fails to load, monitoring continues with the others, and `GET /api/v1/proctoring/status` reports what's missing. Face detection is the one hard requirement.

## Security and privacy

| Requirement | Implementation |
| --- | --- |
| Password hashing | Argon2id (`argon2-cffi`), rehash-on-login when parameters change, minimum 10 characters with letters and digits |
| Authentication and authorisation | JWT bearer tokens with role claims (`student`, `admin`); every admin route depends on an admin token; students can only reach their own sessions |
| Brute-force protection | 5 failed sign-ins locks the account identifier for 15 minutes; unknown accounts take the same time to reject |
| Input validation | Pydantic schemas on every request; images checked by magic bytes, decodability, size (5 MB) and dimensions; multiple-choice answers must match an option |
| Biometric data at rest | Face templates encrypted with Fernet (AES-128-CBC + HMAC-SHA256); raw photos are never stored |
| Evidence at rest | Snapshots downscaled to 640 px, annotated, encrypted, stored outside the web root, path-traversal guarded, served only to admins with `Cache-Control: no-store`, and every view is audit-logged |
| Informed consent | Separate consent for biometric enrolment (account level) and for webcam monitoring (each exam), both timestamped; withdrawing biometric consent deletes the template |
| Visible camera indicator | A persistent red indicator on the exam screen whenever monitoring is active |
| Retention and deletion | Snapshots deleted after `EVIDENCE_RETENTION_DAYS` (30), events after `EVENT_RETENTION_DAYS` (365) via `python main.py retention` (schedule it daily). Students can delete their template; admins can erase a student completely |
| Transport and headers | CORS restricted to the two app origins; `nosniff`, `DENY` framing and `no-referrer` headers; API docs disabled in production |

Before production, also: serve everything over HTTPS; keep `.env` out of version control and use a secrets manager; move from SQLite to PostgreSQL for concurrent use (only `DATABASE_URL` changes); move login throttling and the live registry to a shared store such as Redis if you run several API workers; and run a data-protection impact assessment, since biometric processing is regulated in many jurisdictions (for example GDPR Article 9).

## Configuration

All settings live in `config.py` and can be overridden in `.env`. The most important ones:

| Setting | Default | Meaning |
| --- | --- | --- |
| `FACE_MATCH_THRESHOLD` | 0.30 | Maximum cosine distance accepted as the same person |
| `FACE_NOT_VISIBLE_SECONDS`, `LEFT_CAMERA_SECONDS` | 3, 10 | Absence durations |
| `MULTIPLE_FACES_SECONDS`, `HEAD_DIRECTION_SECONDS` | 2, 5 | Sustained-condition durations |
| `HEAD_YAW_THRESHOLD`, `HEAD_PITCH_UP_THRESHOLD`, `HEAD_PITCH_DOWN_THRESHOLD` | 25, 20, 28 | Degrees |
| `OBJECT_WINDOW_FRAMES`, `OBJECT_MIN_HITS` | 5, 3 | Object persistence rule |
| `PROHIBITED_OBJECTS` | phone, book, laptop | COCO class names to watch |
| `IDENTITY_CHECK_INTERVAL_SECONDS`, `IDENTITY_MISMATCH_CONSECUTIVE` | 10, 2 | Identity checking cadence |
| `EVENT_COOLDOWN_SECONDS` | 30 | Minimum gap between alerts of the same kind |
| `MAX_FRAMES_PER_SECOND` | 2 | Frames analysed per student per second |
| `SAVE_EVIDENCE`, `EVIDENCE_RETENTION_DAYS`, `EVENT_RETENTION_DAYS` | true, 30, 365 | Evidence and retention |
| `ENABLE_OBJECT_DETECTION`, `ENABLE_FACE_RECOGNITION`, `ENABLE_HEAD_POSE` | true | Turn individual detectors off |

## API overview

Interactive documentation is at `http://localhost:8000/docs` in development. All routes are under `/api/v1`.

| Area | Endpoints |
| --- | --- |
| Auth | `POST /auth/students/register`, `POST /auth/students/login`, `POST /auth/admin/login` |
| Student profile | `GET/PATCH /students/me`, `POST /students/me/consent`, `GET/POST/DELETE /students/me/face`, `GET /students/me/history` |
| Exams | `GET /exams`, `GET /exams/{id}`, `POST /exams/{id}/sessions` |
| Sessions | `GET /sessions/{id}`, `POST .../verify-face`, `POST .../start`, `GET .../questions`, `PUT .../answers/{question_id}`, `POST .../submit` |
| Proctoring | `WS /ws/proctoring/{session_id}?token=…`, `GET /proctoring/status` |
| Admin | `/admin/dashboard/stats`, `/admin/students…`, `/admin/exams…`, `/admin/questions/{id}`, `/admin/sessions…`, `/admin/monitoring/live`, `/admin/events…`, `/admin/events/{id}/review`, `/admin/events/{id}/evidence`, `/admin/maintenance/retention` |
| Reports | `/admin/reports/exams/{id}`, `/admin/reports/exams/{id}/sessions.csv`, `/admin/reports/sessions.csv`, `/admin/reports/events.csv` |

The WebSocket protocol is documented at the top of `backend/routes/proctoring.py`.

## Testing

```bash
pytest
```

- `test_rules.py`: durations, grace periods, per-episode limits, cooldowns, object persistence and identity rules
- `test_head_pose.py`: pose recovery against synthetic projections with known angles, and direction semantics
- `test_security_utils.py`: encryption, image validation, login throttling
- `test_recognition_and_monitor.py`: embedding maths, frame throttling, identity scheduling, risk ranking
- `test_passwords_tokens.py`: Argon2id hashing and JWT handling
- `test_api.py`: registration and login, role enforcement, consent, encrypted templates, the full exam flow and grading, auto-submission, question locking, the WebSocket stream with persisted encrypted evidence, review, timelines, CSV export and erasure

API tests replace DeepFace, YOLO and MediaPipe with small fakes (`tests/fakes.py`), so they run quickly without model downloads. Use the notebooks to check real detector behaviour with your own cameras.

## Limitations and responsible use

- **Accuracy varies.** Detection and recognition degrade with poor lighting, low-quality cameras, glasses, head coverings and some skin tones. Measure error rates on your own consented data and tune thresholds before relying on them.
- **Head pose is not gaze.** A turned head does not mean a student is looking at notes; eye movement is reported for context only and never raises a flag by itself.
- **Accessibility.** Students with tics, visual impairments, assistive technology or caring responsibilities may trigger flags innocently. Offer alternative arrangements and take this into account when reviewing.
- **Not tamper-proof.** The app can't detect a second screen, someone outside the camera's view, or audio. It is a deterrent and a review aid, not a guarantee.
- **Scale.** Inference runs on the API server, at about 2 frames per second per student. A single CPU server handles a modest number of simultaneous students; for larger exams, add a GPU, lower `MAX_FRAMES_PER_SECOND`, or run several API workers with a shared store.
- **Mirroring.** The camera preview shows the raw (unmirrored) camera image so that the drawn boxes line up and "left" means the student's own left.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Missing required settings: SECRET_KEY, ENCRYPTION_KEY` | Run `python main.py setup` |
| "No face detection backend is available" | Run `python scripts/download_models.py`. Some OpenCV builds ship without Haar cascades, so the MediaPipe model is the reliable option |
| Camera preview never starts | Use `localhost` or HTTPS, allow camera access, close other apps using the camera, and configure TURN for remote networks |
| "Face recognition is not available on the server" | Check that TensorFlow and `tf-keras` installed correctly; see `GET /api/v1/proctoring/status` |
| Identity verification keeps failing | Improve lighting, re-register the face, or calibrate `FACE_MATCH_THRESHOLD` with notebook 02 |
| "Stored data could not be decrypted" | `ENCRYPTION_KEY` changed. Restore the original key, or have students re-register |
