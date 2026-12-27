"""Safe decoding and validation of untrusted images (uploads and webcam frames)."""
from __future__ import annotations

import base64
import binascii

import cv2
import numpy as np

_SIGNATURES: dict[bytes, str] = {
    b"\xff\xd8\xff": "jpeg",
    b"\x89PNG\r\n\x1a\n": "png",
}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}


class ImageValidationError(ValueError):
    """The supplied data is not an acceptable image."""


def detect_image_format(data: bytes) -> str | None:
    for signature, name in _SIGNATURES.items():
        if data.startswith(signature):
            return name
    return None


def decode_image(data: bytes, max_bytes: int = 5 * 1024 * 1024, max_dimension: int = 4096) -> np.ndarray:
    """Validate and decode JPEG/PNG bytes into a BGR image.

    Checks size, magic bytes (not the client-supplied content type), that OpenCV can
    decode it, and that the dimensions are reasonable.
    """
    if not data:
        raise ImageValidationError("Image is empty.")
    if len(data) > max_bytes:
        raise ImageValidationError(f"Image is larger than {max_bytes // (1024 * 1024)} MB.")
    if detect_image_format(data) is None:
        raise ImageValidationError("Only JPEG and PNG images are accepted.")
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ImageValidationError("Image could not be decoded.")
    height, width = frame.shape[:2]
    if height < 64 or width < 64:
        raise ImageValidationError("Image is too small (minimum 64x64 pixels).")
    if height > max_dimension or width > max_dimension:
        raise ImageValidationError(f"Image dimensions exceed {max_dimension}px.")
    return frame


def decode_base64_image(payload: str, max_bytes: int = 5 * 1024 * 1024, max_dimension: int = 4096) -> np.ndarray:
    if not isinstance(payload, str) or not payload:
        raise ImageValidationError("Frame payload is missing.")
    if payload.startswith("data:"):
        payload = payload.split(",", 1)[-1]
    # Base64 inflates size by 4/3; reject early before decoding.
    if len(payload) > max_bytes * 4 // 3 + 4:
        raise ImageValidationError("Frame is too large.")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageValidationError("Frame is not valid base64.") from exc
    return decode_image(raw, max_bytes=max_bytes, max_dimension=max_dimension)


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ImageValidationError("Frame could not be encoded as JPEG.")
    return buffer.tobytes()


def encode_base64_jpeg(frame: np.ndarray, quality: int = 75) -> str:
    return base64.b64encode(encode_jpeg(frame, quality)).decode("ascii")


def resize_max_side(frame: np.ndarray, max_side: int = 640) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return frame
    return cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
