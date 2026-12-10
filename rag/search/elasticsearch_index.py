"""Elasticsearch BM25 index for PyVi-segmented Vietnamese chunks."""

from __future__ import annotations

import re
from time import perf_counter
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from rag.core.logger.rag.vector_db_logger import VectorDBLogger
from rag.core.schemas.embedding_schemas import Embedding_Document
from rag.core.schemas.search_schemas import SearchHit
from rag.ingestion.policy_metadata import normalize_policy_code, normalize_version_label
from rag.search.base_keyword_search import BaseKeywordSearch
from rag.search.vietnamese_tokenizer import VietnameseTokenizer

_POLICY_CODE_TOKEN_RE = re.compile(r"\b(CS[-_ ]?\d+[A-Z0-9]*)\b", re.IGNORECASE)
_VERSION_TOKEN_RE = re.compile(r"\bv(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_STRUCTURED_PROPERTIES: dict[str, dict[str, Any]] = {
    "merchant_id": {"type": "keyword"},
    "source_name": {"type": "keyword"},
    "policy_code": {"type": "keyword"},
    "version_label": {"type": "keyword"},
    "effective_status": {"type": "keyword"},
    "doc_title": {"type": "text", "analyzer": "vietnamese_pyvi"},
    "scope_summary": {"type": "text", "analyzer": "vietnamese_pyvi"},
}


class ElasticsearchKeywordIndex(BaseKeywordSearch):
    BATCH_SIZE = 64
    DEFAULT_INDEX = "rag-chunks"

    def __init__(
        self,
        *,
        url: str = "http://localhost:9200",
        index_name: str = DEFAULT_INDEX,
        api_key: str | None = None,
        username: str | None = None,
        password: str | None = None,
        request_timeout: float = 30.0,
        client=None,
        tokenizer: VietnameseTokenizer | None = None,
        logger: VectorDBLogger | None = None,
        trace_id: str | None = None,
    ) -> None:
        if not index_name.strip():
            raise ValueError("index_name must not be empty")
        self.index_name = index_name
        self.tokenizer = tokenizer or VietnameseTokenizer()
        self.logger = logger or VectorDBLogger()
        self.trace_id = trace_id
        if (username is None) != (password is None):
            raise ValueError("username and password must be provided together")
        if client is None:
            try:
                from elasticsearch import Elasticsearch
            except ImportError as exc:
                raise ImportError(
                    "ElasticsearchKeywordIndex requires elasticsearch. Install it with: pip install elasticsearch"
                ) from exc
            client_options: dict[str, Any] = {"request_timeout": request_timeout}
            if api_key:
                client_options["api_key"] = api_key
            elif username is not None and password is not None:
                client_options["basic_auth"] = (username, password)
            client = Elasticsearch(url, **client_options)
        self.client = client

    def create_collection(self) -> None:
        if self.client.indices.exists(index=self.index_name):
            # Existing indexes can receive new metadata/tenant fields without rebuilding.
            if hasattr(self.client.indices, "put_mapping"):
                self.client.indices.put_mapping(
                    index=self.index_name,
                    properties=_STRUCTURED_PROPERTIES,
                )
            return
        self.client.indices.create(
            index=self.index_name,
            settings={
                "analysis": {
                    "analyzer": {
                        "vietnamese_pyvi": {
                            "type": "custom",
                            "tokenizer": "whitespace",
                            "filter": ["lowercase"],
                        }
                    }
                }
            },
            mappings={
                "dynamic": True,
                "properties": {
                    "doc_id": {"type": "keyword"},
                    "merchant_id": {"type": "keyword"},
                    "version": {"type": "integer"},
                    "chunk_id": {"type": "keyword"},
                    "chunk_index": {"type": "integer"},
                    "published_version_key": {"type": "keyword"},
                    "text_vi": {"type": "text", "analyzer": "vietnamese_pyvi"},
                    "text_original": {"type": "text"},
                    "topic": {"type": "keyword"},
                    "hierarchical_path": {"type": "text"},
                    "top_heading": {"type": "text", "analyzer": "vietnamese_pyvi"},
                    "section": {"type": "text"},
                    "subsection": {"type": "keyword"},
                    "source_name": {"type": "keyword"},
                    "policy_code": {"type": "keyword"},
                    "version_label": {"type": "keyword"},
                    "effective_status": {"type": "keyword"},
                    "doc_title": {"type": "text", "analyzer": "vietnamese_pyvi"},
                    "scope_summary": {"type": "text", "analyzer": "vietnamese_pyvi"},
                    "payload": {"type": "object", "dynamic": True},
                },
            },
        )

    def index_document(self, document: Embedding_Document, *, version: int) -> int:
        if version <= 0:
            raise ValueError("version must be greater than zero")
        if document.metadata is None:
            raise ValueError("Embedding document must include document metadata")
        merchant_id = _require_merchant_id(document.metadata.merchant_id)

        doc_id = document.metadata.doc_id
        started = perf_counter()
        indexed_count = 0
        for offset in range(0, len(document.blocks), self.BATCH_SIZE):
            operations: list[dict[str, Any]] = []
            for chunk_index, block in enumerate(document.blocks[offset : offset + self.BATCH_SIZE], start=offset):
                payload = block.payload
                text = str(
                    payload.get("text")
                    or payload.get("contextualized_text")
                    or payload.get("raw_text")
                    or ""
                )
                point_id = str(uuid5(NAMESPACE_URL, f"{doc_id} {chunk_index} {version}"))
                source = {
                    **payload,
                    "doc_id": doc_id,
                    "merchant_id": merchant_id,
                    "version": version,
                    "chunk_id": block.chunk_id,
                    "chunk_index": chunk_index,
                    "published_version_key": f"{doc_id}:{version}",
                    "text_original": text,
                    "text_vi": self.tokenizer.tokenize(text),
                    "payload": {**payload, "merchant_id": merchant_id},
                }
                for text_field in ("doc_title", "scope_summary", "top_heading"):
                    raw_val = payload.get(text_field)
                    if isinstance(raw_val, str) and raw_val.strip():
                        source[text_field] = self.tokenizer.tokenize(raw_val)
                operations.extend(
                    [
                        {"index": {"_index": self.index_name, "_id": point_id}},
                        source,
                    ]
                )
            try:
                response = self.client.bulk(operations=operations, refresh=False)
                body = response.body if hasattr(response, "body") else response
                if body.get("errors"):
                    failures = [
                        item for item in body.get("items", []) if any(action.get("error") for action in item.values())
                    ]
                    raise RuntimeError(f"Elasticsearch bulk indexing failed for {len(failures)} chunks")
            except Exception as exc:
                self.logger.emit(
                    trace_id=self.trace_id or "elasticsearch",
                    process="FLUSHING",
                    status="FAIL",
                    message=f"Elasticsearch bulk indexing failed: {exc}",
                    metrics={"backend": "elasticsearch", "batch_count": len(operations) // 2},
                )
                raise
            indexed_count += len(operations) // 2

        self.logger.emit(
            trace_id=self.trace_id or "elasticsearch",
            process="FLUSHING",
            status="SUCCESS",
            message="Đã lập chỉ mục keyword cho các chunk.",
            metrics={
                "backend": "elasticsearch",
                "point_count": indexed_count,
                "batch_size": self.BATCH_SIZE,
                "elapsed_ms": round((perf_counter() - started) * 1000, 2),
            },
        )
        return indexed_count

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        published_versions: dict[str, int] | None = None,
        merchant_id: str,
    ) -> list[SearchHit]:
        if limit <= 0:
            raise ValueError("limit must be greater than zero")
        merchant_id = _require_merchant_id(merchant_id)
        segmented_query = self.tokenizer.tokenize(query)
        if not segmented_query:
            return []
        should_clauses: list[dict[str, Any]] = [
            {
                "multi_match": {
                    "query": segmented_query,
                    "fields": [
                        "text_vi^3",
                        "doc_title^2.5",
                        "top_heading^2",
                        "scope_summary^1.5",
                        "text_original",
                    ],
                    "type": "best_fields",
                }
            }
        ]
        policy_codes = [
            code
            for match in _POLICY_CODE_TOKEN_RE.finditer(query)
            if (code := normalize_policy_code(match.group(1)))
        ]
        if policy_codes:
            should_clauses.append(
                {
                    "terms": {
                        "policy_code": list(dict.fromkeys(policy_codes)),
                        "boost": 3.0,
                    }
                }
            )
        version_labels = [
            ver
            for match in _VERSION_TOKEN_RE.finditer(query)
            if (ver := normalize_version_label(match.group(1)))
        ]
        if version_labels:
            should_clauses.append(
                {
                    "terms": {
                        "version_label": list(dict.fromkeys(version_labels)),
                        "boost": 2.5,
                    }
                }
            )
        es_query: dict[str, Any] = {
            "bool": {
                "should": should_clauses,
                "minimum_should_match": 1,
                "filter": [{"term": {"merchant_id": merchant_id}}],
            }
        }
        if published_versions is not None:
            if not published_versions:
                return []
            es_query["bool"]["filter"].append(
                {
                    "terms": {
                        "published_version_key": [
                            f"{doc_id}:{version}" for doc_id, version in published_versions.items()
                        ]
                    }
                }
            )
        response = self.client.search(
            index=self.index_name,
            size=limit,
            query=es_query,
        )
        body = response.body if hasattr(response, "body") else response
        hits = []
        for hit in body.get("hits", {}).get("hits", []):
            source = hit.get("_source", {})
            hits.append(
                SearchHit(
                    doc_id=source["doc_id"],
                    version=int(source["version"]),
                    chunk_id=source["chunk_id"],
                    chunk_index=int(source["chunk_index"]),
                    text=source.get("text_original", ""),
                    score=float(hit.get("_score", 0.0)),
                    metadata={
                        **(source.get("payload", {}) or {}),
                        "merchant_id": source.get("merchant_id"),
                    },
                )
            )
        return hits

    def delete_version(self, *, doc_id: str, version: int) -> None:
        self.client.delete_by_query(
            index=self.index_name,
            query={
                "bool": {
                    "filter": [
                        {"term": {"doc_id": doc_id}},
                        {"term": {"version": version}},
                    ]
                }
            },
            conflicts="proceed",
            refresh=True,
        )

    def close(self) -> None:
        self.client.close()


def _require_merchant_id(merchant_id: str | None) -> str:
    if not isinstance(merchant_id, str) or not merchant_id.strip():
        raise ValueError("merchant_id is required")
    return merchant_id.strip()
