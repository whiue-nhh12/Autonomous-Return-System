from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rag.core.schemas.retrieval_schemas import Query
from rag.core.schemas.search_schemas import SearchHit
from rag.retrieval.hybrid_search import HybridSearch
from rag.retrieval.pipeline import RetrievalPipeline


class _FakeKeywordBackend:
    def __init__(self, hits: list[SearchHit]) -> None:
        self._hits = hits
        self.queries: list[str] = []

    def search(self, query: str, *, limit: int = 20, published_versions=None, merchant_id: str) -> list[SearchHit]:
        del limit, published_versions, merchant_id
        self.queries.append(query)
        return list(self._hits)


class _FakeVectorBackend:
    def __init__(self, hits: list[SearchHit]) -> None:
        self._hits = hits
        self.queries: list[list[float]] = []

    def search(self, query_vector: list[float], *, published_versions, merchant_id: str, limit: int = 20) -> list[SearchHit]:
        del published_versions, merchant_id, limit
        self.queries.append(query_vector)
        return list(self._hits)


class _FakeQueryEncoder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def encode(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.1, 0.2]


class _FakeQueryRewriter:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def rewrite(self, query: str, *, max_queries: int = 2) -> list[str]:
        self.calls.append(query)
        return [f"rewritten: {query}"][:max_queries]


class _FakeHyDEGenerator:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate(self, query: str) -> str:
        self.calls.append(query)
        return f"hypothetical doc for {query}"


class _StaticClassifier:
    def __init__(self, labels: list[str]) -> None:
        self._labels = labels

    def classify(self, query: str | Query, *, history=None) -> Query:
        del history
        base = query if isinstance(query, Query) else Query(query=query)
        return base.model_copy(update={"status_worthy": list(self._labels)})


def _sample_hit() -> SearchHit:
    return SearchHit(
        doc_id="doc_a",
        version=1,
        chunk_id="chunk-1",
        chunk_index=0,
        text="policy content",
        score=0.9,
        metadata={"merchant_id": "shopviet_default"},
    )


class TestClassifierGatedRouting(unittest.TestCase):
    def _run_with_labels(self, labels: list[str] | None) -> tuple[_FakeQueryRewriter, _FakeHyDEGenerator, _FakeQueryEncoder]:
        keyword = _FakeKeywordBackend([_sample_hit()])
        vector = _FakeVectorBackend([_sample_hit()])
        encoder = _FakeQueryEncoder()
        rewriter = _FakeQueryRewriter()
        hyde = _FakeHyDEGenerator()
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "published_versions.json"
            manifest.write_text(
                json.dumps({"doc_a": {"version": 1, "merchant_id": "shopviet_default"}}),
                encoding="utf-8",
            )
            pipeline = RetrievalPipeline(
                hybrid_search=HybridSearch(vector_backend=vector, keyword_backend=keyword),
                vector_backend=vector,
                query_encoder=encoder,
                manifest_path=manifest,
                query_rewriter=rewriter,
                hyde_generator=hyde,
                query_classifier=_StaticClassifier(labels) if labels is not None else None,
                enable_query_rewriting=True,
                enable_hyde=True,
            )
            try:
                pipeline.retrieve("đơn hàng 2.500.000 VND bị móp vỡ", merchant_id="shopviet_default", limit=2)
            finally:
                pipeline.close()
        return rewriter, hyde, encoder

    def test_normal_and_graph_labels_skip_rewrite_and_hyde(self) -> None:
        for labels in (["Normal"], ["GraphRag"]):
            rewriter, hyde, encoder = self._run_with_labels(labels)
            self.assertEqual(rewriter.calls, [])
            self.assertEqual(hyde.calls, [])
            self.assertEqual(len(encoder.queries), 1)

    def test_query_rewrite_label_triggers_only_rewrite(self) -> None:
        rewriter, hyde, encoder = self._run_with_labels(["QueryRewrite"])
        self.assertEqual(len(rewriter.calls), 1)
        self.assertEqual(hyde.calls, [])
        self.assertEqual(len(encoder.queries), 2)

    def test_hype_label_triggers_only_hyde(self) -> None:
        rewriter, hyde, encoder = self._run_with_labels(["HYPE"])
        self.assertEqual(rewriter.calls, [])
        self.assertEqual(len(hyde.calls), 1)
        self.assertEqual(len(encoder.queries), 2)

    def test_without_classifier_keeps_unconditional_flags(self) -> None:
        rewriter, hyde, encoder = self._run_with_labels(None)
        self.assertEqual(len(rewriter.calls), 1)
        self.assertEqual(len(hyde.calls), 1)
        self.assertEqual(len(encoder.queries), 3)


if __name__ == "__main__":
    unittest.main()
