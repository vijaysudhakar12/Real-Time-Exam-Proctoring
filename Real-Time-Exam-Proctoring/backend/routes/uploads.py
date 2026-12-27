"""Shared helper for validating uploaded image files."""
from __future__ import annotations

import numpy as np
from fastapi import HTTPException, UploadFile, status

from config import settings
from src.utils.image import ALLOWED_CONTENT_TYPES, ImageValidationError, decode_image


async def read_image_upload(upload: UploadFile) -> np.ndarray:
    if upload.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Upload a JPEG or PNG image.")
    data = await upload.read(settings.MAX_UPLOAD_BYTES + 1)
    try:
        return decode_image(data, settings.MAX_UPLOAD_BYTES, settings.MAX_IMAGE_DIMENSION)
    except ImageValidationError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
