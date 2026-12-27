"""Test configuration.

Environment variables are set before any project module is imported so that the
settings singleton picks them up. Heavy ML models are replaced with fakes.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="proctoring-tests-"))
os.environ.update({
    "ENVIRONMENT": "test",
    "SECRET_KEY": "test-secret-key-that-is-long-enough-1234567890",
    "ENCRYPTION_KEY": "q0Yk2yJ7m2q4CGxT1M3bW1i5F4j4rS0r3tJmN9mVf0A=",
    "DATABASE_URL": f"sqlite:///{(_TMP / 'test.db').as_posix()}",
    "EVIDENCE_DIR": str(_TMP / "evidence"),
    "DATA_DIR": str(_TMP),
    "REGISTERED_FACES_DIR": str(_TMP / "faces"),
    "MODELS_DIR": str(_TMP / "models"),
    "LOG_LEVEL": "WARNING",
})

import pytest  # noqa: E402

try:  # API tests need the web stack; pure logic tests do not.
    import fastapi  # noqa: F401
    import sqlalchemy  # noqa: F401

    HAS_WEB_STACK = True
except ImportError:  # pragma: no cover
    HAS_WEB_STACK = False


def pytest_collection_modifyitems(config, items):
    if HAS_WEB_STACK:
        return
    skip = pytest.mark.skip(reason="fastapi/sqlalchemy not installed")
    for item in items:
        if "api" in item.keywords:
            item.add_marker(skip)


def pytest_configure(config):
    config.addinivalue_line("markers", "api: tests that exercise the FastAPI application")
