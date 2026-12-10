"""JSON-lines formatter shared by API, agent, RAG, service, and CLI logs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from typing import Any

from observability.context import current_context
from observability.redaction import redact_text, redact_value


_SAFE_EXTRA_FIELDS = {
    "request_id",
    "return_request_id",
    "child_agent",
    "result_count",
    "has_more",
}


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds")
        message = redact_text(record.getMessage())
        payload: dict[str, Any] = {
            "timestamp": timestamp,
            "level": record.levelname,
            "service": os.getenv("SERVICE_NAME", "automous-return"),
            "logger": record.name,
            "event": "application.log",
            "message": message,
        }
        payload.update(current_context())
        # The legacy RAG/policy adapters still serialize their Pydantic records
        # as the logging message. Flatten those records into the shared schema.
        if message.startswith("{"):
            try:
                legacy_fields = json.loads(message)
            except (TypeError, ValueError):
                legacy_fields = None
            if isinstance(legacy_fields, dict):
                legacy_fields = redact_value(legacy_fields)
                process = legacy_fields.pop("process", None)
                legacy_fields.pop("created_at", None)
                legacy_fields.pop("timestamp", None)
                logger_base = record.name.replace("rag.core.logger.", "").removesuffix("_logger")
                if logger_base.startswith("agents.policy_agent"):
                    logger_base = "agent.policy"
                if process and str(process).lower() not in logger_base.split("."):
                    logger_base = f"{logger_base}.{str(process).lower()}"
                payload["event"] = logger_base if process else "application.log"
                payload["message"] = legacy_fields.pop("message", "")
                payload.update(legacy_fields)
        event_fields = getattr(record, "event_fields", None)
        if isinstance(event_fields, dict):
            payload.update(redact_value(event_fields))
        for field in _SAFE_EXTRA_FIELDS:
            if hasattr(record, field):
                payload[field] = redact_value(getattr(record, field), key=field)
        if record.exc_info:
            exception = record.exc_info[1]
            payload["error"] = {
                "type": exception.__class__.__name__ if exception else "Exception",
            }
        return json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))
