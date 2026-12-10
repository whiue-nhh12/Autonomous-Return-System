"""Small safety net for structured logs; callers should still avoid raw user data."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


_SENSITIVE_PARTS = (
    "password",
    "passwd",
    "secret",
    "token",
    "authorization",
    "cookie",
    "credential",
    "api_key",
    "apikey",
    "card_number",
    "cvv",
    "reason_note",
    "user_message",
    "request_body",
    "response_body",
    "prompt",
    "address",
    "email",
    "phone",
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d .()-]{7,}\d)(?!\w)")


def redact_text(value: str) -> str:
    value = _BEARER_RE.sub("Bearer [REDACTED]", value)
    value = _EMAIL_RE.sub("[REDACTED_EMAIL]", value)
    return _PHONE_RE.sub("[REDACTED_PHONE]", value)


def redact_value(value: Any, *, key: str = "") -> Any:
    normalized_key = key.casefold().replace("-", "_")
    if any(part in normalized_key for part in _SENSITIVE_PARTS):
        return "[REDACTED]"
    if isinstance(value, Mapping):
        return {str(item_key): redact_value(item, key=str(item_key)) for item_key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [redact_value(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value
