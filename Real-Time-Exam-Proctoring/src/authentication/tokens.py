"""JWT access tokens carrying the user id and role."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import jwt

STUDENT_ROLE = "student"
ADMIN_ROLE = "admin"


class TokenError(Exception):
    pass


def create_access_token(subject: int | str, role: str, secret: str, algorithm: str = "HS256",
                        expires_minutes: int = 180) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(subject),
        "role": role,
        "type": "access",
        "iat": now,
        "exp": now + timedelta(minutes=expires_minutes),
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(payload, secret, algorithm=algorithm)


def decode_access_token(token: str, secret: str, algorithm: str = "HS256") -> dict:
    try:
        payload = jwt.decode(token, secret, algorithms=[algorithm], options={"require": ["exp", "sub", "role"]})
    except jwt.ExpiredSignatureError as exc:
        raise TokenError("Token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise TokenError("Token is invalid.") from exc
    if payload.get("type") != "access" or payload.get("role") not in (STUDENT_ROLE, ADMIN_ROLE):
        raise TokenError("Token is invalid.")
    return payload
