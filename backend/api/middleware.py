"""Request correlation and access logging for the FastAPI ASGI app."""

from __future__ import annotations

import logging
from time import perf_counter
from uuid import UUID, uuid4

from observability.context import bind_context
from observability.events import log_event


_LOGGER = logging.getLogger(__name__)


def _request_id(scope: dict) -> UUID:
    headers = dict(scope.get("headers", ()))
    raw_value = headers.get(b"x-request-id", b"").decode("ascii", errors="ignore").strip()
    try:
        return UUID(raw_value)
    except (ValueError, AttributeError):
        return uuid4()


class RequestLoggingMiddleware:
    """Attach a request ID, response header, and one completion event per HTTP call."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        request_id = _request_id(scope)
        trace_id = str(request_id)
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        started = perf_counter()
        response_status = 500
        response_started = False
        method = scope.get("method", "")

        async def send_with_request_id(message) -> None:
            nonlocal response_status, response_started
            if message.get("type") == "http.response.start":
                response_started = True
                response_status = int(message.get("status", 500))
                headers = list(message.get("headers", []))
                if not any(name.lower() == b"x-request-id" for name, _ in headers):
                    headers.append((b"x-request-id", trace_id.encode("ascii")))
                message["headers"] = headers
            await send(message)

        with bind_context(trace_id=trace_id):
            log_event(
                _LOGGER,
                "http.request.started",
                method=method,
            )
            try:
                await self.app(scope, receive, send_with_request_id)
            except Exception as exc:
                log_event(
                    _LOGGER,
                    "http.request.failed",
                    level=logging.ERROR,
                    exc_info=True,
                    method=method,
                    status_code=response_status,
                    error_type=exc.__class__.__name__,
                )
                raise
            finally:
                route = scope.get("route")
                path = getattr(route, "path", None) or "unmatched"
                log_event(
                    _LOGGER,
                    "http.request.completed",
                    level=(
                        logging.ERROR
                        if response_status >= 500
                        else logging.WARNING
                        if response_status >= 400
                        else logging.INFO
                    ),
                    method=method,
                    path=path,
                    status_code=response_status,
                    duration_ms=round((perf_counter() - started) * 1000, 2),
                    response_started=response_started,
                )
