"""Append-only audit event writer used inside existing business transactions."""

from __future__ import annotations

import hashlib
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from backend.models.audit_event import AuditEvent
from observability.context import current_trace_id


def hash_idempotency_key(key: str) -> str:
    """Return a stable fingerprint without storing a replayable key in audit data."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def record_audit_event(
    session: Session,
    *,
    action: str,
    entity_type: str,
    entity_id: UUID,
    actor_id: UUID | None,
    before_state: dict[str, Any] | None = None,
    after_state: dict[str, Any] | None = None,
    details: dict[str, Any] | None = None,
    trace_id: UUID | None = None,
) -> AuditEvent:
    """Add an audit row to the caller's transaction; it commits atomically with it."""
    resolved_trace_id = trace_id
    if resolved_trace_id is None:
        value = current_trace_id()
        if value:
            try:
                resolved_trace_id = UUID(value)
            except ValueError:
                resolved_trace_id = None
    event = AuditEvent(
        trace_id=resolved_trace_id,
        actor_id=actor_id,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        before_state=before_state or {},
        after_state=after_state or {},
        details=details or {},
    )
    session.add(event)
    return event
