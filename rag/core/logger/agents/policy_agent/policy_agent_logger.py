"""Structured JSON logger for policy-agent execution."""

from __future__ import annotations

import json
import logging
from typing import Any

from rag.core.schemas.policy_agent_schemas import (
    PolicyAgentLogRecord,
    PolicyAgentLogStatus,
    PolicyAgentProcess,
)


_LOGGER = logging.getLogger(__name__)


class PolicyAgentLogger:
    def emit(
        self,
        *,
        trace_id: str,
        process: PolicyAgentProcess,
        status: PolicyAgentLogStatus,
        metrics: dict[str, Any] | None = None,
        message: str = "",
    ) -> PolicyAgentLogRecord:
        record = PolicyAgentLogRecord(
            trace_id=trace_id,
            process=process,
            status=status,
            metrics=metrics or {},
            message=message,
        )
        payload = json.dumps(record.model_dump(mode="json"), ensure_ascii=False, default=str)
        log_fn = (
            _LOGGER.error
            if status == "FAIL"
            else _LOGGER.warning
            if status == "WARNING"
            else _LOGGER.info
        )
        log_fn(payload)
        return record
