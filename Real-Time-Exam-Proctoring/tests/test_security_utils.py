import base64

import numpy as np
import pytest

from src.authentication.rate_limit import LoginRateLimiter
from src.utils.crypto import DataCipher, DecryptionError
from src.utils.image import ImageValidationError, decode_base64_image, decode_image, detect_image_format
from tests.fakes import jpeg_bytes


def test_array_encryption_round_trip():
    cipher = DataCipher(DataCipher.generate_key())
    original = np.random.default_rng(0).normal(size=512).astype(np.float32)
    token = cipher.encrypt_array(original)
    assert original.tobytes() not in token
    np.testing.assert_array_equal(cipher.decrypt_array(token), original)


def test_wrong_key_cannot_decrypt():
    token = DataCipher(DataCipher.generate_key()).encrypt_bytes(b"secret")
    with pytest.raises(DecryptionError):
        DataCipher(DataCipher.generate_key()).decrypt_bytes(token)


def test_missing_key_rejected():
    with pytest.raises(ValueError):
        DataCipher("")


def test_image_validation_accepts_jpeg():
    data = jpeg_bytes()
    assert detect_image_format(data) == "jpeg"
    assert decode_image(data).shape == (128, 128, 3)


@pytest.mark.parametrize("data, message", [
    (b"", "empty"),
    (b"GIF89a" + b"0" * 100, "JPEG and PNG"),
    (b"\xff\xd8\xff" + b"garbage" * 10, "decoded"),
])
def test_image_validation_rejects_bad_input(data, message):
    with pytest.raises(ImageValidationError, match=message):
        decode_image(data)


def test_image_validation_limits():
    with pytest.raises(ImageValidationError, match="larger"):
        decode_image(jpeg_bytes(), max_bytes=10)
    with pytest.raises(ImageValidationError, match="too small"):
        decode_image(jpeg_bytes(size=32))


def test_base64_frames():
    payload = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes()).decode()
    assert decode_base64_image(payload).shape[0] == 128
    with pytest.raises(ImageValidationError):
        decode_base64_image("not base64!!")


def test_login_rate_limiter():
    now = [0.0]
    limiter = LoginRateLimiter(max_attempts=3, window_seconds=60, clock=lambda: now[0])
    for _ in range(3):
        limiter.record_failure("A@x.com")
    assert limiter.is_locked("a@x.com")
    now[0] = 61
    assert not limiter.is_locked("a@x.com")
    limiter.record_failure("b")
    limiter.reset("b")
    assert not limiter.is_locked("b")
