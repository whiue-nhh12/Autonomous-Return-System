"""Compatibility adapter to the application-wide structured logger."""

from __future__ import annotations

import json
import logging
from typing import Any

from rag.core.schemas.ingestion_schemas import IngestionLogRecord, ProcessName, ProcessStatus


_LOGGER = logging.getLogger(__name__)


class IngestionLogger:
    def emit(
        self,
        *,
        trace_id: str,
        process: ProcessName,
        status: ProcessStatus,
        message: str = "",
        metrics: dict[str, Any] | None = None,
    ) -> IngestionLogRecord:
        record = IngestionLogRecord(
            trace_id=trace_id,
            process=process,
            status=status,
            message=message,
            metrics=metrics or {},
        )
        payload = record.model_dump(mode="json")
        log_fn = _LOGGER.error if status == "FAILED" else _LOGGER.warning if status == "WARNING" else _LOGGER.info
        log_fn(json.dumps(payload, ensure_ascii=False, default=str))
        return record
