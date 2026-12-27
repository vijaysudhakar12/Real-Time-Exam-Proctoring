"""Face registration and verification. Embeddings are encrypted before storage; images are not kept."""
from __future__ import annotations

import logging

import numpy as np
from sqlalchemy.orm import Session

from backend.services.errors import BadRequest, Conflict, ServiceUnavailable
from config import settings
from src.database.models import FaceProfile, Student
from src.detection.types import VerificationResult
from src.proctoring.model_registry import get_face_recognizer
from src.recognition.face_recognizer import (
    FaceNotFoundError,
    MultipleFacesError,
    build_reference_embedding,
    verify_embeddings,
)
from src.utils.crypto import DataCipher

logger = logging.getLogger(__name__)


def get_cipher() -> DataCipher:
    return DataCipher(settings.ENCRYPTION_KEY)


def _recognizer():
    recognizer = get_face_recognizer()
    if recognizer is None:
        raise ServiceUnavailable("Face recognition is not available on the server.")
    return recognizer


def _embed(image: np.ndarray, label: str) -> np.ndarray:
    try:
        return _recognizer().embed(image, require_single_face=True)
    except FaceNotFoundError as exc:
        raise BadRequest(f"{label}: no face found. Face the camera in good light.") from exc
    except MultipleFacesError as exc:
        raise BadRequest(f"{label}: more than one face is visible. Only you should be in the photo.") from exc
    except RuntimeError as exc:  # model or detector problem, not the student's photo
        logger.exception("Face embedding failed")
        raise ServiceUnavailable(f"Face recognition is not working on the server: {exc}") from exc


def register_face(db: Session, student: Student, images: list[np.ndarray]) -> FaceProfile:
    if student.biometric_consent_at is None:
        raise Conflict("Give consent to biometric processing before registering your face.")
    if not settings.FACE_REGISTRATION_MIN_IMAGES <= len(images) <= settings.FACE_REGISTRATION_MAX_IMAGES:
        raise BadRequest(
            f"Upload between {settings.FACE_REGISTRATION_MIN_IMAGES} and "
            f"{settings.FACE_REGISTRATION_MAX_IMAGES} photos."
        )
    embeddings = [_embed(img, f"Photo {i + 1}") for i, img in enumerate(images)]
    # Reject sets that look like different people (protects against mixed-up uploads).
    if len(embeddings) > 1:
        reference = build_reference_embedding(embeddings)
        for i, emb in enumerate(embeddings):
            if not verify_embeddings(emb, reference, settings.FACE_MATCH_THRESHOLD).verified:
                raise BadRequest(f"Photo {i + 1} does not look like the other photos. Retake it.")
    reference = build_reference_embedding(embeddings)
    encrypted = get_cipher().encrypt_array(reference.astype(np.float32))

    profile = student.face_profile
    if profile is None:
        profile = FaceProfile(student_id=student.id, encrypted_embedding=encrypted,
                              model_name=_recognizer().model_name, embedding_dim=int(reference.size),
                              sample_count=len(embeddings))
        db.add(profile)
    else:
        profile.encrypted_embedding = encrypted
        profile.model_name = _recognizer().model_name
        profile.embedding_dim = int(reference.size)
        profile.sample_count = len(embeddings)
    db.commit()
    db.refresh(profile)
    return profile


def load_reference_embedding(profile: FaceProfile | None) -> np.ndarray | None:
    if profile is None:
        return None
    return get_cipher().decrypt_array(profile.encrypted_embedding)


def verify_student_face(student: Student, image: np.ndarray) -> VerificationResult:
    reference = load_reference_embedding(student.face_profile)
    if reference is None:
        raise Conflict("Register your face before verifying your identity.")
    live = _embed(image, "Photo")
    return verify_embeddings(live, reference, settings.FACE_MATCH_THRESHOLD)


def delete_face_profile(db: Session, student: Student) -> bool:
    if student.face_profile is None:
        return False
    student.face_profile = None  # delete-orphan cascade removes the row
    db.commit()
    return True
