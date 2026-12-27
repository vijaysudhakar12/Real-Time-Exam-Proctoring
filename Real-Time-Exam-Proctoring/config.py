"""Central configuration for the Real-Time Exam Proctoring System.

All values can be overridden with environment variables or a ``.env`` file in
the project root. Run ``python main.py setup`` to create a ``.env`` file with
freshly generated secrets.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------------ app
    APP_NAME: str = "Exam Proctoring System"
    ENVIRONMENT: str = "development"  # development | production | test
    LOG_LEVEL: str = "INFO"

    # ------------------------------------------------------------- security
    SECRET_KEY: str = ""  # JWT signing key, required
    ENCRYPTION_KEY: str = ""  # Fernet key for biometric data and evidence, required
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 180
    LOGIN_MAX_ATTEMPTS: int = 5
    LOGIN_LOCKOUT_MINUTES: int = 15
    CORS_ORIGINS: list[str] = ["http://localhost:8501", "http://localhost:8502"]

    # ------------------------------------------------------------- services
    DATABASE_URL: str = f"sqlite:///{(BASE_DIR / 'data' / 'proctoring.db').as_posix()}"
    API_BASE_URL: str = "http://localhost:8000"
    API_HOST: str = "127.0.0.1"
    API_PORT: int = 8000

    # ---------------------------------------------------------------- paths
    DATA_DIR: Path = BASE_DIR / "data"
    EVIDENCE_DIR: Path = BASE_DIR / "data" / "processed" / "evidence"
    REGISTERED_FACES_DIR: Path = BASE_DIR / "data" / "registered_faces"
    MODELS_DIR: Path = BASE_DIR / "models"

    # --------------------------------------------------------------- models
    FACE_DETECTOR_MODEL: Path = BASE_DIR / "models" / "face_detection" / "blaze_face_short_range.tflite"
    FACE_LANDMARKER_MODEL: Path = BASE_DIR / "models" / "face_detection" / "face_landmarker.task"
    YOLO_MODEL: str = str(BASE_DIR / "models" / "object_detection" / "yolo11n.pt")
    FACE_RECOGNITION_MODEL: str = "Facenet512"
    FACE_RECOGNITION_DETECTOR: str = "opencv"
    ENABLE_OBJECT_DETECTION: bool = True
    ENABLE_FACE_RECOGNITION: bool = True
    ENABLE_HEAD_POSE: bool = True

    # ----------------------------------------------------------- thresholds
    FACE_DETECTION_CONFIDENCE: float = Field(0.6, ge=0.0, le=1.0)
    # Cosine distance between live and registered embeddings. 0.30 is the
    # DeepFace reference value for Facenet512; tune it on your own data.
    FACE_MATCH_THRESHOLD: float = Field(0.30, gt=0.0, lt=2.0)
    FACE_REGISTRATION_MIN_IMAGES: int = 1
    FACE_REGISTRATION_MAX_IMAGES: int = 5
    OBJECT_CONFIDENCE: float = Field(0.5, ge=0.0, le=1.0)
    PROHIBITED_OBJECTS: list[str] = ["cell phone", "book", "laptop"]

    HEAD_YAW_THRESHOLD: float = 25.0  # degrees left/right
    HEAD_PITCH_UP_THRESHOLD: float = 20.0  # degrees up
    HEAD_PITCH_DOWN_THRESHOLD: float = 28.0  # looking down at paper is common, so allow more

    # Duration rules (seconds), grace gaps and cooldowns reduce false positives.
    FACE_NOT_VISIBLE_SECONDS: float = 3.0
    LEFT_CAMERA_SECONDS: float = 10.0
    MULTIPLE_FACES_SECONDS: float = 2.0
    HEAD_DIRECTION_SECONDS: float = 5.0
    DETECTION_GRACE_SECONDS: float = 1.0
    OBJECT_WINDOW_FRAMES: int = 5
    OBJECT_MIN_HITS: int = 3
    IDENTITY_CHECK_INTERVAL_SECONDS: float = 10.0
    IDENTITY_MISMATCH_CONSECUTIVE: int = 2
    EVENT_COOLDOWN_SECONDS: float = 30.0
    MAX_FRAMES_PER_SECOND: float = 2.0

    # ----------------------------------------------------- uploads & privacy
    MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024
    MAX_IMAGE_DIMENSION: int = 4096
    SAVE_EVIDENCE: bool = True
    EVIDENCE_RETENTION_DAYS: int = 30
    EVENT_RETENTION_DAYS: int = 365
    AUTO_SUBMIT_CHECK_SECONDS: int = 30

    @field_validator("ENVIRONMENT")
    @classmethod
    def _env(cls, value: str) -> str:
        value = value.lower()
        if value not in {"development", "production", "test"}:
            raise ValueError("ENVIRONMENT must be development, production or test")
        return value

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"

    def require_secrets(self) -> None:
        """Fail fast with a helpful message when secrets are missing."""
        missing = [name for name in ("SECRET_KEY", "ENCRYPTION_KEY") if not getattr(self, name)]
        if missing:
            raise RuntimeError(
                f"Missing required settings: {', '.join(missing)}. "
                "Run `python main.py setup` to generate a .env file."
            )
        if len(self.SECRET_KEY) < 32:
            raise RuntimeError("SECRET_KEY must be at least 32 characters long.")

    def ensure_directories(self) -> None:
        for path in (self.DATA_DIR, self.EVIDENCE_DIR, self.REGISTERED_FACES_DIR, self.MODELS_DIR):
            Path(path).mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
