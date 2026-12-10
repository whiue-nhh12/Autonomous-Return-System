import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from evaluation.rag.dataset import ChunkRef, EvalQuestion
from evaluation.rag.metrics import evaluate_retrieval, format_evaluation_report
from evaluation.rag.runner import resolve_eval_settings
from rag.core.schemas.graphrag_schemas import GraphEvidence, PolicyRule, QueryResult
from rag.core.schemas.retrieval_schemas import Query
from rag.core.schemas.search_schemas import SearchHit
from rag.retrieval.config import RetrievalSettings
from rag.retrieval.hybrid_search import HybridSearch
from rag.retrieval.pipeline import RetrievalPipeline
from rag.vector_db.qdrant_db import QdrantDB


def _hit(
    chunk_id: str,
    *,
    doc_id: str = "doc-1",
    version: int = 1,
    chunk_index: int = 0,
    merchant_id: str = "shop-a",
    score: float = 0.5,
    text: str = "policy text",
) -> SearchHit:
    return SearchHit(
        doc_id=doc_id,
        version=version,
        chunk_id=chunk_id,
        chunk_index=chunk_index,
        text=text,
        score=score,
        metadata={"merchant_id": merchant_id, "doc_id": doc_id, "version": version},
    )


class _StubKeywordBackend:
    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits

    def search(self, query: str, *, published_versions: dict[str, int], merchant_id: str, limit: int = 20):
        return list(self.hits[:limit])

    def close(self) -> None:
        pass


class _StubVectorBackend:
    def __init__(self, search_hits: list[SearchHit], store: dict[str, SearchHit]) -> None:
        self.search_hits = search_hits
        self.store = store
        self.fetched_batches: list[list[str]] = []

    def search(self, query_vector: list[float], *, published_versions: dict[str, int], merchant_id: str, limit: int = 20):
        return list(self.search_hits[:limit])

    def get_by_chunk_ids(
        self,
        chunk_ids,
        *,
        published_versions: dict[str, int],
        merchant_id: str,
    ) -> list[SearchHit]:
        batch = list(chunk_ids)
        self.fetched_batches.append(batch)
        hits: list[SearchHit] = []
        for cid in batch:
            hit = self.store.get(cid)
            if (
                hit is not None
                and published_versions.get(hit.doc_id) == hit.version
                and (hit.metadata or {}).get("merchant_id") == merchant_id
            ):
                hits.append(hit)
        return hits


class _StubEncoder:
    def encode(self, text: str) -> list[float]:
        return [0.1] * 4


class _StubReranker:
    def __init__(self, scores_by_chunk: dict[str, float]) -> None:
        self.scores_by_chunk = scores_by_chunk
        self.seen_chunk_ids: list[str] = []

    def score(self, query: str, hits: list[SearchHit]) -> list[float]:
        self.seen_chunk_ids = [hit.chunk_id for hit in hits]
        return [self.scores_by_chunk.get(hit.chunk_id, 0.0) for hit in hits]


class _StubGraphExtractor:
    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def extract_query(self, query_text: str):
        if self.should_fail:
            raise RuntimeError("graph extractor unavailable")
        return SimpleNamespace(query_text=query_text)


class _StubGraphRepo:
    def __init__(self, results: list[QueryResult]) -> None:
        self.results = results

    def query_policy_rules(self, graph_query, *, merchant_id: str, limit: int = 10):
        return list(self.results[:limit])


class TestQdrantGetByChunkIds(unittest.TestCase):
    def test_enforces_tenant_and_published_version_and_preserves_order(self):
        client = MagicMock()
        client.scroll.return_value = (
            [
                SimpleNamespace(
                    id="p-2",
                    payload={
                        "doc_id": "doc-2",
                        "version": 1,
                        "chunk_id": "chunk-b",
                        "chunk_index": 2,
                        "text": "second chunk",
                        "merchant_id": "shop-a",
                    },
                ),
                SimpleNamespace(
                    id="p-retired",
                    payload={
                        "doc_id": "doc-1",
                        "version": 1,
                        "chunk_id": "chunk-retired",
                        "chunk_index": 0,
                        "text": "old retired version",
                        "merchant_id": "shop-a",
                    },
                ),
                SimpleNamespace(
                    id="p-other-tenant",
                    payload={
                        "doc_id": "doc-1",
                        "version": 2,
                        "chunk_id": "chunk-other-tenant",
                        "chunk_index": 0,
                        "text": "wrong tenant",
                        "merchant_id": "shop-b",
                    },
                ),
                SimpleNamespace(
                    id="p-1",
                    payload={
                        "doc_id": "doc-1",
                        "version": 2,
                        "chunk_id": "chunk-a",
                        "chunk_index": 1,
                        "text": "first chunk",
                        "merchant_id": "shop-a",
                    },
                ),
            ],
            None,
        )
        db = QdrantDB(client=client)
        hits = db.get_by_chunk_ids(
            ["chunk-a", "chunk-retired", "chunk-other-tenant", "chunk-b", "chunk-a"],
            published_versions={"doc-1": 2, "doc-2": 1},
            merchant_id="shop-a",
        )
        self.assertEqual([h.chunk_id for h in hits], ["chunk-a", "chunk-b"])
        self.assertEqual(client.scroll.call_count, 1)

    def test_skips_scroll_when_inputs_empty(self):
        client = MagicMock()
        db = QdrantDB(client=client)
        self.assertEqual(db.get_by_chunk_ids([], published_versions={"doc-1": 1}, merchant_id="shop-a"), [])
        self.assertEqual(db.get_by_chunk_ids(["c1"], published_versions={}, merchant_id="shop-a"), [])
        client.scroll.assert_not_called()


class TestGraphChunkFusionPipeline(unittest.TestCase):
    def _make_graph_result(self, *, chunk_ids: list[str], merchant_id: str = "shop-a") -> QueryResult:
        return QueryResult(
            rule_id="rule-1",
            rule=PolicyRule(
                id="rule-1",
                merchant_id=merchant_id,
                source_chunks=chunk_ids,
                source_chunk_id=chunk_ids[0] if chunk_ids else None,
            ),
            evidence=GraphEvidence(rule_id="rule-1", source_chunks=chunk_ids, evidence_text=["evidence"]),
            score=0.95,
        )

    def test_fuses_missing_graph_chunk_into_reranker_without_refetching_existing(self):
        existing_hit = _hit("chunk-existing", doc_id="doc-1", chunk_index=0, score=0.8)
        missing_graph_hit = _hit("chunk-graph-only", doc_id="doc-2", chunk_index=4, score=0.0, text="key policy")
        other_hit = _hit("chunk-other", doc_id="doc-3", chunk_index=1, score=0.7)

        vector_backend = _StubVectorBackend(
            search_hits=[existing_hit, other_hit],
            store={"chunk-existing": existing_hit, "chunk-graph-only": missing_graph_hit},
        )
        keyword_backend = _StubKeywordBackend([existing_hit])
        reranker = _StubReranker({"chunk-graph-only": 5.0, "chunk-existing": 2.0, "chunk-other": 1.0})
        pipeline = RetrievalPipeline(
            hybrid_search=HybridSearch(vector_backend=vector_backend, keyword_backend=keyword_backend),
            vector_backend=vector_backend,
            query_encoder=_StubEncoder(),
            published_versions_loader=lambda _m: {"doc-1": 1, "doc-2": 1, "doc-3": 1},
            reranker=reranker,
            enable_reranker=True,
            graph_repository=_StubGraphRepo([self._make_graph_result(chunk_ids=["chunk-existing", "chunk-graph-only"])]),
            graph_extractor=_StubGraphExtractor(),
            enable_graph_chunk_fusion=True,
            graph_rrf_weight=0.75,
        )
        try:
            result = pipeline.retrieve(
                Query(query="policy check", status_worthy=["GraphRag"]),
                limit=2,
                merchant_id="shop-a",
            )
        finally:
            pipeline.close()

        # Only the missing chunk was batch-fetched; existing chunk was reused from text search.
        self.assertEqual(vector_backend.fetched_batches, [["chunk-graph-only"]])
        self.assertIn("chunk-graph-only", reranker.seen_chunk_ids)
        # Graph-pointed chunk promoted to Rank #1 by Reranker, while total limit=2 is respected.
        self.assertEqual([item.hit.chunk_id for item in result.rag_doc], ["chunk-graph-only", "chunk-existing"])
        self.assertEqual(len(result.graph_doc), 1)

    def test_disabled_graph_fusion_keeps_rag_doc_unchanged_but_returns_graph_doc(self):
        existing_hit = _hit("chunk-existing", doc_id="doc-1", chunk_index=0, score=0.8)
        missing_graph_hit = _hit("chunk-graph-only", doc_id="doc-2", chunk_index=4)
        vector_backend = _StubVectorBackend(
            search_hits=[existing_hit],
            store={"chunk-graph-only": missing_graph_hit},
        )
        pipeline = RetrievalPipeline(
            hybrid_search=HybridSearch(vector_backend=vector_backend, keyword_backend=_StubKeywordBackend([])),
            vector_backend=vector_backend,
            query_encoder=_StubEncoder(),
            published_versions_loader=lambda _m: {"doc-1": 1, "doc-2": 1},
            graph_repository=_StubGraphRepo([self._make_graph_result(chunk_ids=["chunk-graph-only"])]),
            graph_extractor=_StubGraphExtractor(),
            enable_graph_chunk_fusion=False,
        )
        try:
            result = pipeline.retrieve(
                Query(query="policy check", status_worthy=["GraphRag"]),
                limit=5,
                merchant_id="shop-a",
            )
        finally:
            pipeline.close()

        self.assertEqual(vector_backend.fetched_batches, [])
        self.assertEqual([item.hit.chunk_id for item in result.rag_doc], ["chunk-existing"])
        self.assertEqual(len(result.graph_doc), 1)

    def test_graph_failure_falls_back_gracefully_to_text_results(self):
        existing_hit = _hit("chunk-existing", doc_id="doc-1", chunk_index=0, score=0.8)
        vector_backend = _StubVectorBackend(search_hits=[existing_hit], store={})
        pipeline = RetrievalPipeline(
            hybrid_search=HybridSearch(vector_backend=vector_backend, keyword_backend=_StubKeywordBackend([])),
            vector_backend=vector_backend,
            query_encoder=_StubEncoder(),
            published_versions_loader=lambda _m: {"doc-1": 1},
            graph_repository=_StubGraphRepo([]),
            graph_extractor=_StubGraphExtractor(should_fail=True),
            enable_graph_chunk_fusion=True,
        )
        try:
            result = pipeline.retrieve(
                Query(query="policy check", status_worthy=["GraphRag"]),
                limit=5,
                merchant_id="shop-a",
            )
        finally:
            pipeline.close()

        self.assertEqual([item.hit.chunk_id for item in result.rag_doc], ["chunk-existing"])
        self.assertEqual(result.graph_doc, [])


class TestGraphDiagnosticsAndRunnerOverride(unittest.TestCase):
    def test_evaluate_retrieval_records_graph_diagnostics_and_formats_report(self):
        question = EvalQuestion(
            question_id="Q52",
            question="So sanh v1 va v2?",
            category="Versioned Policy Logic",
            expected_docs=("28_shopviet_hang_hoa_v2.pdf",),
            expected_chunks=(ChunkRef("28_shopviet_hang_hoa_v2.pdf", 4),),
        )
        run_result = {
            "input": {"status_worthy": ["GraphRag", "MultiDoc"]},
            "output": {
                "rag_documents": [
                    {
                        "doc_id": "doc-28",
                        "chunk_id": "chunk-graph-4",
                        "chunk_index": 4,
                        "score": 0.9,
                        "rerank_score": 2.1,
                    }
                ],
                "graph_documents": [
                    {
                        "source": "GRAPH-1",
                        "rule": {"id": "r1", "source_chunks": ["chunk-graph-4", "chunk-other"]},
                    }
                ],
            },
        }
        report = evaluate_retrieval(
            [(question, run_result)],
            doc_source_names={"doc-28": "28_shopviet_hang_hoa_v2.pdf"},
            k_values=(1, 5),
            reranker_enabled=True,
        )
        report["config"] = {
            "merchant_id": "shopviet_default",
            "dataset": "mini.json",
            "embedding_model": "BAAI/bge-m3",
            "query_classification": True,
            "reranker": True,
            "hyde": False,
            "query_rewriting": False,
            "graph_rag": True,
            "graph_chunk_fusion": True,
            "max_chunks_per_doc": 3,
        }
        self.assertEqual(
            report["graph_diagnostics"],
            {
                "graph_hit_queries": 1,
                "total_graph_source_chunks": 2,
                "graph_chunks_in_top_k": 1,
            },
        )
        formatted = format_evaluation_report(report)
        self.assertIn("graph_fusion=ON", formatted)
        self.assertIn("Graph diagnostics: hits=1/1 | source_chunks=2 | in_top_k=1", formatted)

    def test_resolve_eval_settings_overrides_graph_fusion(self):
        base = RetrievalSettings(_env_file=None, enable_graph_chunk_fusion=True)
        disabled = resolve_eval_settings(base, graph_fusion_override="off")
        self.assertFalse(disabled.enable_graph_chunk_fusion)
        enabled = resolve_eval_settings(disabled, graph_fusion_override="on")
        self.assertTrue(enabled.enable_graph_chunk_fusion)


if __name__ == "__main__":
    unittest.main()
