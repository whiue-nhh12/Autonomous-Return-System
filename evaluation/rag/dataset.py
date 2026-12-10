"""Load and validate RAG retrieval evaluation datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ChunkRef:
    """Reference to a chunk identified by document name/id and zero-based chunk_index."""

    doc: str
    chunk_index: int


@dataclass(frozen=True)
class EvalQuestion:
    """Single evaluation question with optional doc-level and chunk-level ground truth."""

    question_id: str
    question: str
    category: str | None = None
    expected_docs: tuple[str, ...] = ()
    expected_chunk_ids: tuple[str, ...] = ()
    expected_chunks: tuple[ChunkRef, ...] = ()
    sample_answer: str | None = None

    @property
    def has_chunk_labels(self) -> bool:
        return bool(self.expected_chunk_ids or self.expected_chunks)

    @property
    def has_doc_labels(self) -> bool:
        return bool(self.expected_docs)


def _dedupe_preserve_order(items: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item for item in items if item))


def _parse_doc_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [part.strip() for part in raw.split(",") if part.strip()]
    if isinstance(raw, list):
        docs: list[str] = []
        for entry in raw:
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError("expected_docs entries must be non-empty strings")
            docs.append(entry.strip())
        return docs
    raise TypeError("source_doc / expected_docs must be a string or list of strings")


def _parse_chunk_ids(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw.strip(),) if raw.strip() else ()
    if not isinstance(raw, list):
        raise TypeError("expected_chunk_ids must be a list of strings")
    chunk_ids: list[str] = []
    for entry in raw:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("expected_chunk_ids entries must be non-empty strings")
        chunk_ids.append(entry.strip())
    return _dedupe_preserve_order(chunk_ids)


def _parse_chunk_refs(raw: Any, *, fallback_docs: tuple[str, ...]) -> tuple[ChunkRef, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise TypeError("expected_chunks must be a list")

    refs: list[ChunkRef] = []
    seen: set[ChunkRef] = set()
    for entry in raw:
        if isinstance(entry, str):
            if "#" not in entry:
                raise ValueError(
                    f"Chunk reference string '{entry}' must follow '<doc>#<chunk_index>'"
                )
            doc_part, idx_part = entry.rsplit("#", 1)
            doc_name = doc_part.strip()
            if not doc_name:
                raise ValueError(f"Missing document name in chunk reference '{entry}'")
            try:
                chunk_index = int(idx_part.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid chunk_index in '{entry}'") from exc
        elif isinstance(entry, dict):
            raw_doc = entry.get("source_doc") or entry.get("doc") or entry.get("doc_id")
            if raw_doc is None and len(fallback_docs) == 1:
                raw_doc = fallback_docs[0]
            if not isinstance(raw_doc, str) or not raw_doc.strip():
                raise ValueError("expected_chunks object requires 'source_doc' (or 'doc_id')")
            doc_name = raw_doc.strip()
            raw_index = entry.get("chunk_index")
            if isinstance(raw_index, bool) or not isinstance(raw_index, int):
                raise TypeError("expected_chunks object requires integer 'chunk_index'")
            chunk_index = raw_index
        else:
            raise TypeError("expected_chunks entries must be objects or '<doc>#<index>' strings")

        if chunk_index < 0:
            raise ValueError("chunk_index cannot be negative")
        ref = ChunkRef(doc=doc_name, chunk_index=chunk_index)
        if ref not in seen:
            seen.add(ref)
            refs.append(ref)
    return tuple(refs)


def load_eval_dataset(dataset_path: Path, *, max_questions: int = 0) -> list[EvalQuestion]:
    """Load evaluation questions from JSON, supporting both sample_questions and chunk-labeled schemas."""
    if max_questions < 0:
        raise ValueError("max_questions cannot be negative")
    resolved = dataset_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {resolved}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in dataset file {resolved}: {exc}") from exc

    if isinstance(payload, dict) and isinstance(payload.get("questions"), list):
        items = payload["questions"]
    elif isinstance(payload, list):
        items = payload
    else:
        raise TypeError(f"Dataset file {resolved} must contain a JSON array or {{'questions': [...]}}")

    questions: list[EvalQuestion] = []
    for index, item in enumerate(items, start=1):
        if isinstance(item, str) and item.strip():
            questions.append(EvalQuestion(question_id=f"Q{index:02d}", question=item.strip()))
            continue
        if not isinstance(item, dict):
            raise TypeError(f"Question entry #{index} in {resolved} must be a string or object")
        text = item.get("question")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Question entry #{index} in {resolved} is missing a non-empty 'question'")

        question_id = str(item.get("id") or f"Q{index:02d}").strip()
        raw_category = item.get("category")
        category = str(raw_category).strip() if isinstance(raw_category, str) and raw_category.strip() else None

        doc_list = _parse_doc_list(item.get("expected_docs"))
        doc_list.extend(_parse_doc_list(item.get("source_doc")))
        expected_docs = _dedupe_preserve_order(doc_list)

        expected_chunk_ids = _parse_chunk_ids(item.get("expected_chunk_ids"))
        expected_chunks = _parse_chunk_refs(item.get("expected_chunks"), fallback_docs=expected_docs)
        if expected_chunk_ids and expected_chunks:
            raise ValueError(
                f"Question {question_id} cannot specify both 'expected_chunk_ids' and "
                "'expected_chunks'; use one format per question to avoid double-counting Recall@K"
            )
        if expected_chunks and not expected_docs:
            expected_docs = _dedupe_preserve_order([ref.doc for ref in expected_chunks])

        raw_answer = item.get("sample_answer") or item.get("reference")
        sample_answer = str(raw_answer).strip() if isinstance(raw_answer, str) and raw_answer.strip() else None

        questions.append(
            EvalQuestion(
                question_id=question_id,
                question=text.strip(),
                category=category,
                expected_docs=expected_docs,
                expected_chunk_ids=expected_chunk_ids,
                expected_chunks=expected_chunks,
                sample_answer=sample_answer,
            )
        )

    if not questions:
        raise ValueError(f"Dataset file {resolved} contains no questions")
    if max_questions > 0:
        return questions[:max_questions]
    return questions
