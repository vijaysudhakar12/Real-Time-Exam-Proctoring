"""Symmetric encryption for biometric data and evidence at rest (Fernet: AES-128-CBC + HMAC-SHA256)."""
from __future__ import annotations

import io

import numpy as np
from cryptography.fernet import Fernet, InvalidToken


class DecryptionError(Exception):
    """Raised when ciphertext cannot be decrypted (wrong key or tampered data)."""


class DataCipher:
    def __init__(self, key: str | bytes):
        if not key:
            raise ValueError("An encryption key is required. Run `python main.py setup`.")
        self._fernet = Fernet(key.encode() if isinstance(key, str) else key)

    @staticmethod
    def generate_key() -> str:
        return Fernet.generate_key().decode()

    def encrypt_bytes(self, data: bytes) -> bytes:
        return self._fernet.encrypt(data)

    def decrypt_bytes(self, token: bytes) -> bytes:
        try:
            return self._fernet.decrypt(token)
        except InvalidToken as exc:
            raise DecryptionError("Unable to decrypt data: wrong key or corrupted data") from exc

    def encrypt_array(self, array: np.ndarray) -> bytes:
        buffer = io.BytesIO()
        np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)
        return self.encrypt_bytes(buffer.getvalue())

    def decrypt_array(self, token: bytes) -> np.ndarray:
        return np.load(io.BytesIO(self.decrypt_bytes(token)), allow_pickle=False)
