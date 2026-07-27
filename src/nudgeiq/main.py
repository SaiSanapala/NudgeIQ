"""FastAPI application entry point."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette import status
from starlette.middleware.cors import CORSMiddleware

from nudgeiq.api.dashboard_routes import router as dashboard_router
from nudgeiq.api.data_routes import router as data_router
from nudgeiq.api.experiment_routes import router as experiment_router
from nudgeiq.api.monitoring_routes import router as monitoring_router
from nudgeiq.api.operations_routes import router as operations_router
from nudgeiq.api.ranking_routes import router as ranking_router
from nudgeiq.api.recommendation_routes import router as recommendation_router
from nudgeiq.api.routes import router
from nudgeiq.api.uplift_routes import router as uplift_router
from nudgeiq.cache.client import RedisClient
from nudgeiq.core.logging import configure_logging
from nudgeiq.core.request_id import RequestIdMiddleware
from nudgeiq.database.session import Database
from nudgeiq.monitoring.prometheus import instrument_http
from nudgeiq.settings import Settings, get_settings

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a configured FastAPI application instance."""
    configured_settings = settings

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app_settings = configured_settings or get_settings()
        configure_logging(app_settings.logging_level)
        app.state.settings = app_settings
        app.state.database = Database(app_settings.database_url)
        app.state.redis = RedisClient(app_settings.redis_url)
        logger.info("application started", extra={"environment": app_settings.environment})
        try:
            yield
        finally:
            await app.state.redis.close()
            await app.state.database.dispose()
            logger.info("application stopped")

    app = FastAPI(
        title=configured_settings.app_name if configured_settings else "NudgeIQ",
        debug=configured_settings.debug if configured_settings else False,
        lifespan=lifespan,
    )
    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(
            configured_settings.cors_origins
            if configured_settings
            else ["http://localhost:3000", "http://127.0.0.1:3000"]
        ),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Idempotency-Key", "X-Request-ID"],
    )
    app.middleware("http")(instrument_http)
    app.include_router(router)
    app.include_router(data_router)
    app.include_router(recommendation_router)
    app.include_router(ranking_router)
    app.include_router(uplift_router)
    app.include_router(experiment_router)
    app.include_router(monitoring_router)
    app.include_router(operations_router)
    app.include_router(dashboard_router)
    _register_exception_handlers(app)
    return app


def _register_exception_handlers(app: FastAPI) -> None:
    """Install consistent API error responses."""

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": exc.errors(),
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "unhandled application exception",
            extra={"request_id": getattr(request.state, "request_id", None)},
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "Internal server error",
                "request_id": getattr(request.state, "request_id", None),
            },
        )


app = create_app()
