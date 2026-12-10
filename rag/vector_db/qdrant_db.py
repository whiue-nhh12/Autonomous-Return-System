"""Qdrant adapter for embedded documents."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from uuid import NAMESPACE_URL, uuid4, uuid5

from rag.core.logger.rag.vector_db_logger import VectorDBLogger
from rag.core.schemas.embedding_schemas import Embedding_Document
from rag.core.schemas.search_schemas import SearchHit
from rag.vector_db.base import Base_VectorDB


@dataclass
class _Point:
    id: str
    vector: list[float]
    payload: dict


class QdrantDB(Base_VectorDB):
    """Store 1024-dimensional embeddings in a cosine-similarity collection."""

    VECTOR_SIZE = 1024
    BATCH_SIZE = 64
    DEFAULT_COLLECTION = "embedding_documents"
    INDEXED_PAYLOAD_FIELDS = ("doc_id", "chunk_id", "version", "chunk_index", "topic", "merchant_id")

    def __init__(
        self,
        *,
        url: str = "http://localhost:6333",
        collection_name: str = DEFAULT_COLLECTION,
        client=None,
        logger: VectorDBLogger | None = None,
        trace_id: str | None = None,
    ) -> None:
        if not collection_name.strip():
            raise ValueError("collection_name must not be empty")
        self.collection_name = collection_name
        self.trace_id = trace_id or str(uuid4())
        self.logger = logger or VectorDBLogger()
        if client is None:
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:
                raise ImportError("QdrantDB requires qdrant-client. Install it with: pip install qdrant-client") from exc
            client = QdrantClient(url=url)
        self.client = client

    def create_collection(self) -> None:
        from qdrant_client.http import models

        if self.client.collection_exists(self.collection_name):
            collection = self.client.get_collection(self.collection_name)
            vector_config = collection.config.params.vectors
            vector_size = getattr(vector_config, "size", None)
            if vector_size is None:
                raise ValueError(
                    f"Qdrant collection {self.collection_name!r} does not use a single unnamed vector. "
                    "Recreate it with the configured embedding schema."
                )
            if vector_size != self.VECTOR_SIZE:
                raise ValueError(
                    f"Qdrant collection {self.collection_name!r} uses {vector_size}-dimensional vectors, "
                    f"but this application requires {self.VECTOR_SIZE}. Delete and recreate the collection "
                    "before ingesting documents."
                )
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(size=self.VECTOR_SIZE, distance=models.Distance.COSINE),
        )

    def create_payload_indexes(self) -> None:
        from qdrant_client.http import models

        for field_name in self.INDEXED_PAYLOAD_FIELDS:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=(
                    models.PayloadSchemaType.INTEGER
                    if field_name in {"version", "chunk_index"}
                    else models.PayloadSchemaType.KEYWORD
                ),
            )

    @staticmethod
    def point_id(*, doc_id: str, chunk_index: int, version: int) -> str:
        value = f"{doc_id} {chunk_index} {version}"
        return str(uuid5(NAMESPACE_URL, value))

    def load(self, document: Embedding_Document, *, version: int = 1) -> int:
        try:
            from qdrant_client.http import models
            point_type = models.PointStruct
        except ImportError:
            point_type = _Point

        if version <= 0:
            raise ValueError("version must be greater than zero")
        if document.metadata is None or not document.metadata.doc_id:
            raise ValueError("Embedding document must include document metadata")
        doc_id = document.metadata.doc_id
        merchant_id = _require_merchant_id(document.metadata.merchant_id)
        started = perf_counter()
        points = []
        for chunk_index, block in enumerate(document.blocks):
            if len(block.embedding) != self.VECTOR_SIZE:
                raise ValueError(f"Embedding must have {self.VECTOR_SIZE} dimensions")
            payload = {
                **block.payload,
                "doc_id": doc_id,
                "chunk_id": block.chunk_id,
                "chunk_index": chunk_index,
                "version": version,
                "merchant_id": merchant_id,
            }
            points.append(
                point_type(
                    id=self.point_id(doc_id=doc_id, chunk_index=chunk_index, version=version),
                    vector=block.embedding,
                    payload=payload,
                )
            )

        for offset in range(0, len(points), self.BATCH_SIZE):
            self.client.upload_points(
                collection_name=self.collection_name,
                points=points[offset : offset + self.BATCH_SIZE],
            )
        self.logger.emit(
            trace_id=self.trace_id,
            process="FLUSHING",
            status="SUCCESS",
            message="Đã lưu embedding vào Qdrant.",
            metrics={
                "point_count": len(points),
                "batch_size": self.BATCH_SIZE,
                "elapsed_ms": round((perf_counter() - started) * 1000, 2),
            },
        )
        return len(points)

    def close(self) -> None:
        self.client.close()

    @staticmethod
    def _build_tenant_published_filter(
        models,
        *,
        merchant_id: str,
        published_versions: dict[str, int],
        extra_must: Sequence | None = None,
    ):
        must = [
            models.FieldCondition(
                key="merchant_id",
                match=models.MatchValue(value=merchant_id),
            ),
            *(extra_must or ()),
        ]
        published_filters = [
            models.Filter(
                must=[
                    models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
                    models.FieldCondition(key="version", match=models.MatchValue(value=version)),
                ]
            )
            for doc_id, version in published_versions.items()
        ]
        return models.Filter(must=must, should=published_filters)

    @staticmethod
    def _point_to_search_hit(
        point,
        *,
        published_versions: dict[str, int],
        merchant_id: str,
        default_score: float = 0.0,
    ) -> SearchHit | None:
        payload = point.payload or {}
        doc_id = str(payload.get("doc_id", ""))
        version = int(payload.get("version", 0))
        if published_versions.get(doc_id) != version or payload.get("merchant_id") != merchant_id:
            return None
        raw_score = getattr(point, "score", None)
        score = float(raw_score) if raw_score is not None else default_score
        return SearchHit(
            doc_id=doc_id,
            version=version,
            chunk_id=str(payload.get("chunk_id", point.id)),
            chunk_index=int(payload.get("chunk_index", 0)),
            text=str(payload.get("text", "")),
            score=score,
            metadata=payload,
        )

    def search(
        self,
        query_vector: list[float],
        *,
        published_versions: dict[str, int],
        merchant_id: str,
        limit: int = 20,
    ) -> list[SearchHit]:
        from qdrant_client.http import models

        if len(query_vector) != self.VECTOR_SIZE:
            raise ValueError(f"Query vector must have {self.VECTOR_SIZE} dimensions")
        if limit <= 0:
            raise ValueError("limit must be greater than zero")
        merchant_id = _require_merchant_id(merchant_id)
        if not published_versions:
            return []

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=self._build_tenant_published_filter(
                models,
                merchant_id=merchant_id,
                published_versions=published_versions,
            ),
            limit=limit,
            with_payload=True,
        )
        points = response.points if hasattr(response, "points") else response.get("points", [])
        hits = []
        for point in points:
            hit = self._point_to_search_hit(
                point,
                published_versions=published_versions,
                merchant_id=merchant_id,
            )
            if hit is not None:
                hits.append(hit)
        return hits

    def get_by_chunk_ids(
        self,
        chunk_ids: Sequence[str],
        *,
        published_versions: dict[str, int],
        merchant_id: str,
    ) -> list[SearchHit]:
        """Batch-fetch published tenant-scoped chunks by chunk_id, preserving requested order."""
        from qdrant_client.http import models

        merchant_id = _require_merchant_id(merchant_id)
        if not published_versions:
            return []
        ordered_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in chunk_ids:
            cleaned = str(raw_id or "").strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                ordered_ids.append(cleaned)
        if not ordered_ids:
            return []

        scroll_filter = self._build_tenant_published_filter(
            models,
            merchant_id=merchant_id,
            published_versions=published_versions,
            extra_must=[
                models.FieldCondition(
                    key="chunk_id",
                    match=models.MatchAny(any=ordered_ids),
                )
            ],
        )
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=scroll_filter,
            limit=max(len(ordered_ids) * 2, len(ordered_ids)),
            with_payload=True,
            with_vectors=False,
        )
        hits_by_id: dict[str, SearchHit] = {}
        for point in points or ():
            hit = self._point_to_search_hit(
                point,
                published_versions=published_versions,
                merchant_id=merchant_id,
            )
            if hit is not None and hit.chunk_id not in hits_by_id:
                hits_by_id[hit.chunk_id] = hit
        return [hits_by_id[cid] for cid in ordered_ids if cid in hits_by_id]

    def get_doc_chunks(
        self,
        doc_id: str,
        *,
        version: int,
        chunk_indices: Sequence[int] | None = None,
        merchant_id: str,
    ) -> list[SearchHit]:
        """Fetch published chunks for one document (specific indices or all), sorted by chunk_index."""
        from qdrant_client.http import models

        merchant_id = _require_merchant_id(merchant_id)
        if not doc_id or version <= 0:
            return []
        extra_must = [
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
            models.FieldCondition(key="version", match=models.MatchValue(value=version)),
        ]
        wanted: list[int] | None = None
        if chunk_indices is not None:
            wanted = sorted({int(idx) for idx in chunk_indices if int(idx) >= 0})
            if not wanted:
                return []
            extra_must.append(
                models.FieldCondition(key="chunk_index", match=models.MatchAny(any=wanted))
            )

        scroll_filter = self._build_tenant_published_filter(
            models,
            merchant_id=merchant_id,
            published_versions={doc_id: version},
            extra_must=extra_must,
        )
        by_index: dict[int, SearchHit] = {}
        published_versions = {doc_id: version}
        if wanted is not None:
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=max(len(wanted) * 2, len(wanted)),
                with_payload=True,
                with_vectors=False,
            )
            for point in points or ():
                hit = self._point_to_search_hit(
                    point,
                    published_versions=published_versions,
                    merchant_id=merchant_id,
                )
                if hit is not None and hit.chunk_index not in by_index:
                    by_index[hit.chunk_index] = hit
            return [by_index[idx] for idx in wanted if idx in by_index]

        next_offset = None
        while True:
            scroll_kwargs = {
                "collection_name": self.collection_name,
                "scroll_filter": scroll_filter,
                "limit": 100,
                "with_payload": True,
                "with_vectors": False,
            }
            if next_offset is not None:
                scroll_kwargs["offset"] = next_offset
            points, next_offset = self.client.scroll(**scroll_kwargs)
            for point in points or ():
                hit = self._point_to_search_hit(
                    point,
                    published_versions=published_versions,
                    merchant_id=merchant_id,
                )
                if hit is not None and hit.chunk_index not in by_index:
                    by_index[hit.chunk_index] = hit
            if next_offset is None or not points:
                break
        return [by_index[idx] for idx in sorted(by_index)]

    def delete_version(self, *, doc_id: str, version: int) -> None:
        try:
            from qdrant_client.http import models
        except ImportError as exc:
            raise ImportError("QdrantDB requires qdrant-client for version cleanup") from exc
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
                        models.FieldCondition(key="version", match=models.MatchValue(value=version)),
                    ]
                )
            ),
        )


def _require_merchant_id(merchant_id: str | None) -> str:
    if not isinstance(merchant_id, str) or not merchant_id.strip():
        raise ValueError("merchant_id is required")
    return merchant_id.strip()
