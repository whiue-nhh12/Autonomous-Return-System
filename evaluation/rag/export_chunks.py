"""Export published chunks from Qdrant + PostgreSQL for ground-truth labeling.

Examples:
    python -m evaluation.rag.export_chunks --merchant-id shopviet_default
    python -m evaluation.rag.export_chunks --merchant-id shopviet_default --output evaluation/rag/chunks_catalog.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from sqlalchemy import select

from rag.core.config import get_settings
from rag.document_store.document.models import DocumentRow, DocumentVersionRow
from rag.document_store.document.repository import PostgresDocumentRepository
from rag.vector_db.qdrant_db import QdrantDB

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_published_documents(
    repository: PostgresDocumentRepository,
    merchant_id: str,
) -> dict[str, dict[str, Any]]:
    """Return published doc_id -> {version, source_name} mapping for one merchant."""
    merchant = merchant_id.strip()
    if not merchant:
        raise ValueError("merchant_id must not be empty")
    with repository.session_factory() as session:
        rows = session.execute(
            select(
                DocumentRow.doc_id,
                DocumentRow.published_version_number,
                DocumentVersionRow.source_name,
            )
            .join(
                DocumentVersionRow,
                (DocumentVersionRow.doc_id == DocumentRow.doc_id)
                & (DocumentVersionRow.version_number == DocumentRow.published_version_number),
            )
            .where(
                DocumentRow.merchant_id == merchant,
                DocumentRow.published_version_number.is_not(None),
            )
        ).all()
    return {
        str(doc_id): {
            "version": int(version),
            "source_name": Path(str(source_name)).name,
        }
        for doc_id, version, source_name in rows
        if doc_id and version is not None
    }


def collect_published_chunks(
    qdrant_client: Any,
    *,
    collection_name: str,
    merchant_id: str,
    published_docs: Mapping[str, Mapping[str, Any]],
    batch_size: int = 256,
    preview_chars: int = 240,
) -> list[dict[str, Any]]:
    """Scroll Qdrant and return sorted chunk records for the published document versions."""
    if not published_docs:
        return []
    from qdrant_client.http import models

    merchant = merchant_id.strip()
    published_filters = [
        models.Filter(
            must=[
                models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
                models.FieldCondition(
                    key="version", match=models.MatchValue(value=int(info["version"]))
                ),
            ]
        )
        for doc_id, info in published_docs.items()
    ]
    scroll_filter = models.Filter(
        must=[models.FieldCondition(key="merchant_id", match=models.MatchValue(value=merchant))],
        should=published_filters,
    )

    chunks: list[dict[str, Any]] = []
    offset: Any = None
    while True:
        points, next_offset = qdrant_client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = getattr(point, "payload", None) or {}
            doc_id = str(payload.get("doc_id") or "")
            doc_info = published_docs.get(doc_id)
            if doc_info is None:
                continue
            version = int(payload.get("version") or 0)
            if version != int(doc_info["version"]):
                continue
            full_text = str(payload.get("text") or "")
            preview = " ".join(full_text.split())
            if preview_chars > 0 and len(preview) > preview_chars:
                preview = preview[: preview_chars - 3] + "..."
            chunks.append(
                {
                    "source_name": doc_info["source_name"],
                    "doc_id": doc_id,
                    "version": version,
                    "chunk_index": int(payload.get("chunk_index", 0)),
                    "chunk_id": str(payload.get("chunk_id") or getattr(point, "id", "")),
                    "top_heading": str(payload.get("top_heading") or ""),
                    "section": str(payload.get("section") or ""),
                    "hierarchical_path": str(
                        payload.get("hierarchical_path")
                        or payload.get("hierachical_path")
                        or ""
                    ),
                    "text_preview": preview,
                    "text": full_text,
                }
            )
        if next_offset is None or not points:
            break
        offset = next_offset

    chunks.sort(key=lambda item: (item["source_name"], item["doc_id"], item["chunk_index"]))
    return chunks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export published Qdrant chunks with chunk_id and chunk_index for labeling."
    )
    parser.add_argument("--merchant-id", required=True, help="Merchant scope to export")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/rag/chunks_catalog.json"),
        help="Destination JSON path (default: evaluation/rag/chunks_catalog.json)",
    )
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=240,
        help="Maximum characters in text_preview (0 keeps full length)",
    )
    parser.add_argument(
        "--omit-full-text",
        action="store_true",
        help="Store only text_preview without full chunk text to keep the catalog compact",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="backslashreplace")

    args = build_parser().parse_args(argv)
    if args.preview_chars < 0:
        raise SystemExit("--preview-chars cannot be negative")

    app_settings = get_settings()
    dotenv = dotenv_values(_PROJECT_ROOT / ".env")
    qdrant_url = os.getenv("QDRANT_URL") or str(dotenv.get("QDRANT_URL") or "http://localhost:6333")
    qdrant_collection = str(dotenv.get("QDRANT_COLLECTION") or QdrantDB.DEFAULT_COLLECTION)

    repository = PostgresDocumentRepository(app_settings.storage_settings.postgres_url_value)
    vector_db = QdrantDB(url=qdrant_url, collection_name=qdrant_collection)
    try:
        published_docs = load_published_documents(repository, args.merchant_id)
        chunks = collect_published_chunks(
            vector_db.client,
            collection_name=qdrant_collection,
            merchant_id=args.merchant_id,
            published_docs=published_docs,
            preview_chars=args.preview_chars,
        )
    finally:
        vector_db.close()
        repository.engine.dispose()

    if args.omit_full_text:
        for chunk in chunks:
            chunk.pop("text", None)

    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "merchant_id": args.merchant_id,
        "collection_name": qdrant_collection,
        "document_count": len(published_docs),
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {len(chunks)} chunks across {len(published_docs)} docs to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
