"""Idempotent logging configuration for the whole Python process."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
from logging.handlers import RotatingFileHandler

from observability.formatter import JsonLogFormatter


_HANDLER_MARKER = "_automous_return_json_handler"


def configure_logging() -> None:
    """Configure JSON stdout logging and an optional rotating local file sink.

    Set ``LOG_FILE`` to enable a local file such as ``logs/runtime.jsonl``.
    Production deployments should normally leave it unset and collect stdout.
    """
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)

    stream_ready = False
    for handler in root.handlers:
        handler.setFormatter(JsonLogFormatter())
        if getattr(handler, _HANDLER_MARKER, False) == "stdout" or (
            isinstance(handler, logging.StreamHandler)
            and handler.stream in (sys.stdout, sys.stderr)
        ):
            setattr(handler, _HANDLER_MARKER, "stdout")
            stream_ready = True
    if not stream_ready:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLogFormatter())
        setattr(handler, _HANDLER_MARKER, "stdout")
        root.addHandler(handler)

    log_file = os.getenv("LOG_FILE", "").strip()
    if log_file:
        target = Path(log_file).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        for handler in root.handlers:
            if getattr(handler, _HANDLER_MARKER, None) == str(target):
                break
        else:
            handler = RotatingFileHandler(
                target,
                maxBytes=int(os.getenv("LOG_FILE_MAX_BYTES", "10485760")),
                backupCount=int(os.getenv("LOG_FILE_BACKUP_COUNT", "5")),
                encoding="utf-8",
            )
            handler.setFormatter(JsonLogFormatter())
            setattr(handler, _HANDLER_MARKER, str(target))
            root.addHandler(handler)

    # The ASGI middleware owns access events, so suppress Uvicorn's duplicate
    # plain-text access output. Route Uvicorn runtime messages through root JSON.
    logging.getLogger("uvicorn.access").disabled = True
    uvicorn_logger = logging.getLogger("uvicorn")
    uvicorn_logger.handlers.clear()
    uvicorn_logger.propagate = True
    uvicorn_error = logging.getLogger("uvicorn.error")
    uvicorn_error.handlers.clear()
    uvicorn_error.propagate = True
