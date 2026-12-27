import pytest

pytest.importorskip("argon2")

from src.authentication.passwords import hash_password, password_problems, verify_password  # noqa: E402
from src.authentication.tokens import (  # noqa: E402
    ADMIN_ROLE,
    STUDENT_ROLE,
    TokenError,
    create_access_token,
    decode_access_token,
)

SECRET = "x" * 40


def test_password_hash_round_trip():
    hashed = hash_password("Sup3r-secret-pw")
    assert hashed.startswith("$argon2id$")
    assert verify_password("Sup3r-secret-pw", hashed)
    assert not verify_password("wrong", hashed)
    assert not verify_password("anything", "not-a-hash")


def test_password_policy():
    assert password_problems("short1")
    assert password_problems("onlyletterslong")
    assert not password_problems("letters-and-123")


def test_token_round_trip_and_tampering():
    token = create_access_token(7, STUDENT_ROLE, SECRET)
    payload = decode_access_token(token, SECRET)
    assert payload["sub"] == "7" and payload["role"] == STUDENT_ROLE
    with pytest.raises(TokenError):
        decode_access_token(token, "y" * 40)
    with pytest.raises(TokenError):
        decode_access_token(token[:-2] + "aa", SECRET)


def test_expired_token():
    token = create_access_token(1, ADMIN_ROLE, SECRET, expires_minutes=-1)
    with pytest.raises(TokenError, match="expired"):
        decode_access_token(token, SECRET)
