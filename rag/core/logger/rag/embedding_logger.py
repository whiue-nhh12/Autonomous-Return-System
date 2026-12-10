"""Structured JSON logger for the embedding stage."""

from __future__ import annotations

import json
import logging
from typing import Any

from rag.core.schemas.embedding_schemas import (
    EmbeddingLogRecord,
    EmbeddingProcess,
    EmbeddingStatus,
)


_LOGGER = logging.getLogger(__name__)


class EmbeddingLogger:
    def emit(
        self,
        *,
        trace_id: str,
        process: EmbeddingProcess,
        status: EmbeddingStatus,
        metrics: dict[str, Any] | None = None,
        message: str = "",
    ) -> EmbeddingLogRecord:
        record = EmbeddingLogRecord(
            trace_id=trace_id,
            process=process,
            status=status,
            metrics=metrics or {},
            message=message,
        )
        payload = record.model_dump(mode="json")
        log_fn = _LOGGER.error if status == "FAIL" else _LOGGER.warning if status == "WARNING" else _LOGGER.info
        log_fn(json.dumps(payload, ensure_ascii=False, default=str))
        return record
