"""Logger và record riêng cho công đoạn cleaning."""

from __future__ import annotations

import json
import logging
from typing import Any

from rag.cleaning.schemas import CleaningLogRecord, CleaningProcess, CleaningStatus


_LOGGER = logging.getLogger(__name__)


class CleaningLogger:
    """Ghi JSON log chỉ cho các process của cleaning."""

    def emit(
        self,
        *,
        trace_id: str,
        process: CleaningProcess,
        status: CleaningStatus,
        message: str = "",
        metrics: dict[str, Any] | None = None,
    ) -> CleaningLogRecord:
        record = CleaningLogRecord(
            trace_id=trace_id,
            process=process,
            status=status,
            message=message,
            metrics=metrics or {},
        )
        payload = record.model_dump(mode="json")
        log_fn = _LOGGER.error if status == "FAIL" else _LOGGER.warning if status == "WARNING" else _LOGGER.info
        log_fn(json.dumps(payload, ensure_ascii=False, default=str))
        return record
