"""Extract structured policy metadata from parsed blocks and source names."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import PurePosixPath

from rag.core.schemas.ingestion_schemas import BlockType, ContentBlock

_POLICY_CODE_RE = re.compile(r"\b(CS[-_ ]?\d+[A-Z0-9]*)\b", re.IGNORECASE)
_PAGE_HEADER_RE = re.compile(r"^(?:trang|page)\s+\d+(?:\s*/\s*\d+)?$", re.IGNORECASE)
_VERSION_IN_TEXT_RE = re.compile(r"phiên\s*bản\s*:?\s*v?(\d+(?:\.\d+)?)", re.IGNORECASE)
_VERSION_IN_NAME_RE = re.compile(r"(?:^|[_\-\s])v(\d+(?:\.\d+)?)(?=[._\-\s]|$)", re.IGNORECASE)
_STATUS_IN_TEXT_RE = re.compile(
    r"trạng\s*thái\s*:?\s*([^\n|]+)",
    re.IGNORECASE,
)
_NON_TITLE_PREFIXES = (
    "mã chính sách",
    "merchant id",
    "phiên bản",
    "hiệu lực từ",
    "trạng thái",
    "tài liệu mẫu",
    "áp dụng cho",
)


def _is_non_title_line(line: str) -> bool:
    cleaned = line.strip().lstrip("-*• ").strip()
    if len(cleaned) < 6:
        return True
    if _PAGE_HEADER_RE.fullmatch(cleaned):
        return True
    folded = cleaned.casefold()
    if any(folded.startswith(prefix) for prefix in _NON_TITLE_PREFIXES):
        return True
    first_token = cleaned.split()[0]
    return bool(_POLICY_CODE_RE.fullmatch(first_token) or _POLICY_CODE_RE.match(cleaned))


def normalize_policy_code(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip().upper().replace("_", "-").replace(" ", "")
    if cleaned.startswith("CS") and len(cleaned) > 2 and cleaned[2] != "-":
        cleaned = f"CS-{cleaned[2:]}"
    return cleaned or None


def normalize_version_label(raw: str | None) -> str | None:
    if not raw:
        return None
    value = raw.strip().lower().lstrip("v")
    if not value:
        return None
    if value.endswith(".0") and value[:-2].isdigit():
        value = value[:-2]
    return f"v{value}"


def extract_policy_metadata(
    blocks: Sequence[ContentBlock],
    *,
    source_name: str,
    manifest_code: str | None = None,
    manifest_status: str | None = None,
) -> dict[str, str | None]:
    """Extract policy_code, doc_title, version_label, effective_status, and scope_summary."""
    file_name = PurePosixPath(source_name.replace("\\", "/")).name
    head_blocks = list(blocks[:12])
    head_texts = [block.raw_text.strip() for block in head_blocks if block.raw_text.strip()]
    joined_head = "\n".join(head_texts)

    doc_title: str | None = None
    for prefer_heading in (True, False):
        for block in head_blocks:
            if prefer_heading and block.block_type != BlockType.HEADING:
                continue
            for raw_line in block.raw_text.splitlines():
                candidate = raw_line.strip()
                if candidate and not _is_non_title_line(candidate):
                    doc_title = candidate
                    break
            if doc_title is not None:
                break
        if doc_title is not None:
            break

    code_match = _POLICY_CODE_RE.search(joined_head)
    policy_code = normalize_policy_code(manifest_code or (code_match.group(1) if code_match else None))

    name_ver_match = _VERSION_IN_NAME_RE.search(PurePosixPath(file_name).stem)
    text_ver_match = _VERSION_IN_TEXT_RE.search(joined_head)
    raw_version = (
        name_ver_match.group(1)
        if name_ver_match is not None
        else (text_ver_match.group(1) if text_ver_match is not None else None)
    )
    version_label = normalize_version_label(raw_version)

    status_match = _STATUS_IN_TEXT_RE.search(joined_head)
    raw_status = (status_match.group(1).strip() if status_match is not None else "") or (
        manifest_status.strip() if isinstance(manifest_status, str) else ""
    )
    effective_status = raw_status or None

    scope_summary: str | None = None
    for text in head_texts:
        for line in text.splitlines():
            cleaned = line.strip().lstrip("-*• ").strip()
            if cleaned.lower().startswith("áp dụng cho"):
                scope_summary = cleaned[:220]
                break
        if scope_summary is not None:
            break

    return {
        "policy_code": policy_code,
        "doc_title": doc_title,
        "version_label": version_label,
        "effective_status": effective_status,
        "scope_summary": scope_summary,
    }
