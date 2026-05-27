"""FastAPI entrypoint."""

from __future__ import annotations

import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import api_router
from backend.config import get_settings
from backend.logging_config import configure_logging, request_id_var


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging()

    app = FastAPI(
        title="Regime Engine API",
        version="0.1.0",
        description="Regime-aware risk and allocation platform.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        token = request_id_var.set(request.headers.get("X-Request-ID") or uuid.uuid4().hex)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        return response

    app.include_router(api_router)
    return app


app = create_app()
