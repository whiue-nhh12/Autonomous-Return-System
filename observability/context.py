"""Context-local fields attached to every structured log record."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, Iterator


_LOG_CONTEXT: ContextVar[dict[str, Any]] = ContextVar("log_context", default={})


def current_context() -> dict[str, Any]:
    """Return a copy of the current request's non-sensitive correlation fields."""
    return dict(_LOG_CONTEXT.get())


def current_trace_id() -> str | None:
    value = _LOG_CONTEXT.get().get("trace_id")
    return str(value) if value else None


@contextmanager
def bind_context(**fields: Any) -> Iterator[None]:
    """Temporarily add correlation fields, restoring the previous context on exit."""
    merged = current_context()
    merged.update({key: value for key, value in fields.items() if value is not None})
    token: Token[dict[str, Any]] = _LOG_CONTEXT.set(merged)
    try:
        yield
    finally:
        _LOG_CONTEXT.reset(token)
