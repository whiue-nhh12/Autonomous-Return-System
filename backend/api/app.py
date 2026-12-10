"""FastAPI application factory for an already composed manager graph."""

import logging

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from agent.orchestration.graph import ManagerAgentGraph
from backend.api.manager import create_manager_router
from backend.api.middleware import RequestLoggingMiddleware
from backend.api.returns import create_return_admin_router
from observability.config import configure_logging
from observability.events import log_event


_LOGGER = logging.getLogger(__name__)


def create_app(manager: ManagerAgentGraph) -> FastAPI:
    """Create the HTTP app after the host composes configured agent workers."""
    configure_logging()
    app = FastAPI(title="Automous Return Agent API")
    app.add_middleware(RequestLoggingMiddleware)

    @app.exception_handler(StarletteHTTPException)
    async def log_http_exception(request: Request, exc: StarletteHTTPException):
        cause = exc.__cause__
        route = request.scope.get("route")
        log_event(
            _LOGGER,
            "http.request.rejected",
            level=logging.ERROR if exc.status_code >= 500 else logging.WARNING,
            path=getattr(route, "path", None) or "unmatched",
            method=request.method,
            status_code=exc.status_code,
            error_type=(cause.__class__.__name__ if cause else exc.__class__.__name__),
        )
        return JSONResponse(
            {"detail": exc.detail},
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def log_validation_error(request: Request, exc: RequestValidationError):
        route = request.scope.get("route")
        log_event(
            _LOGGER,
            "http.request.invalid",
            level=logging.WARNING,
            path=getattr(route, "path", None) or "unmatched",
            method=request.method,
            status_code=422,
            error_count=len(exc.errors()),
        )
        return await request_validation_exception_handler(request, exc)

    app.include_router(create_manager_router(manager))
    app.include_router(create_return_admin_router(manager))
    return app
