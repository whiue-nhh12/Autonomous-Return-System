"""Structured JSON logger for vector database operations."""

from __future__ import annotations

import json
import logging
from typing import Any

from rag.core.schemas.vector_db_schemas import VectorDBLogRecord, VectorDBProcess, VectorDBStatus


_LOGGER = logging.getLogger(__name__)


class VectorDBLogger:
    def emit(
        self,
        *,
        trace_id: str,
        process: VectorDBProcess,
        status: VectorDBStatus,
        metrics: dict[str, Any] | None = None,
        message: str = "",
    ) -> VectorDBLogRecord:
        record = VectorDBLogRecord(
            trace_id=trace_id,
            process=process,
            status=status,
            metrics=metrics or {},
            message=message,
        )
        log_fn = _LOGGER.error if status == "FAIL" else _LOGGER.warning if status == "WARNING" else _LOGGER.info
        log_fn(json.dumps(record.model_dump(mode="json"), ensure_ascii=False, default=str))
        return record
