"""Helpers for emitting consistent structured application events."""

from __future__ import annotations

import logging
from typing import Any

from observability.context import current_context


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    exc_info: Any = None,
    **fields: Any,
) -> None:
    """Write a named event as JSON fields through the configured root handler."""
    event_fields = {"event": event, **current_context(), **fields}
    logger.log(level, event, extra={"event_fields": event_fields}, exc_info=exc_info)
