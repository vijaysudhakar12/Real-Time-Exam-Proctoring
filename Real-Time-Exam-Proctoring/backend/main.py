"""FastAPI application factory.

Run with: uvicorn backend.main:create_app --factory   (or `python main.py api`)
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import sessionmaker
from starlette.concurrency import run_in_threadpool

from backend.routes import admin, auth, exams, proctoring, reports, students
from backend.services import exam_service
from backend.services.errors import ServiceError
from config import settings
from src.database.base import SessionLocal, create_all
from src.utils.crypto import DecryptionError
from src.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)


async def _auto_submit_loop(app: FastAPI) -> None:
    """Submit sessions whose time ran out even if the student closed the browser."""
    while True:
        await asyncio.sleep(settings.AUTO_SUBMIT_CHECK_SECONDS)
        try:
            def job():
                with app.state.session_factory() as db:
                    return exam_service.auto_submit_expired(db)

            count = await run_in_threadpool(job)
            if count:
                logger.info("Auto-submitted %d expired session(s)", count)
        except Exception:
            logger.exception("Auto-submit check failed")


def create_app(session_factory: sessionmaker | None = None, run_background_tasks: bool = True) -> FastAPI:
    configure_logging(settings.LOG_LEVEL)
    settings.require_secrets()
    settings.ensure_directories()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if session_factory is None:
            create_all()
        task = asyncio.create_task(_auto_submit_loop(app)) if run_background_tasks else None
        yield
        if task:
            task.cancel()

    app = FastAPI(
        title=settings.APP_NAME,
        version="1.0.0",
        description="AI-assisted online exam proctoring API. Flags are signals for human review, not verdicts.",
        lifespan=lifespan,
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None,
    )
    app.state.session_factory = session_factory or SessionLocal

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    @app.exception_handler(ServiceError)
    async def service_error_handler(_request: Request, exc: ServiceError):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.exception_handler(DecryptionError)
    async def decryption_error_handler(_request: Request, _exc: DecryptionError):
        logger.error("Decryption failed: check that ENCRYPTION_KEY has not changed")
        return JSONResponse(status_code=500, content={"detail": "Stored data could not be decrypted."})

    @app.get("/health", tags=["health"])
    def health():
        return {"status": "ok"}

    for router in (auth.router, students.router, exams.router, proctoring.router, admin.router, reports.router):
        app.include_router(router, prefix="/api/v1")
    return app

