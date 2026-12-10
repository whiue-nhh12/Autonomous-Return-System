"""Durable audit events for committed return and refund transitions."""

from backend.audit.service import record_audit_event

__all__ = ["record_audit_event"]
