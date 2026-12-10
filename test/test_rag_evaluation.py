from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from evaluation.rag import (
    ChunkRef,
    EvalQuestion,
    compute_ranking_metrics,
    evaluate_retrieval,
    format_evaluation_report,
    load_eval_dataset,
)
from evaluation.rag.export_chunks import collect_published_chunks
from evaluation.rag.runner import main as runner_main
from evaluation.rag.runner import parse_k_list, resolve_eval_settings, run_evaluation
from rag.core.schemas.retrieval_schemas import Query, RetrieveResult
from rag.core.schemas.search_schemas import SearchHit
from rag.retrieval.config import RetrievalSettings
from rag.retrieval.hybrid_search import HybridSearchResult
from rag.retrieval.pipeline import RetrievalPipeline, RetrievalResult
from rag.retrieval.query_classifier import QueryClassifier
from scripts.query import _retrieval_context


class TestRagEvaluationDataset(unittest.TestCase):
    def test_load_sample_questions_splits_multi_doc_source(self) -> None:
        dataset_path = Path("data/sample_questions.json")
        questions = load_eval_dataset(dataset_path)
        self.assertGreaterEqual(len(questions), 30)
        q15 = next(item for item in questions if item.question_id == "Q15")
        self.assertEqual(
            q15.expected_docs,
            (
                "01_thuong_mai_dien_tu_hang_hoa.pdf",
                "03_thoi_trang.pdf",
                "08_khoa_hoc_truc_tuyen.pdf",
            ),
        )
        self.assertTrue(q15.has_doc_labels)
        self.assertFalse(q15.has_chunk_labels)

    def test_load_dataset_supports_chunk_ids_and_chunk_refs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "golden.json"
            path.write_text(
                json.dumps(
                    {
                        "questions": [
                            {
                                "id": "G1",
                                "category": "ChunkRef",
                                "source_doc": "01_policy.pdf",
                                "expected_chunks": [
                                    {"source_doc": "01_policy.pdf", "chunk_index": 2},
                                    "02_other.pdf#5",
                                ],
                                "question": "Cau hoi 1?",
                            },
                            {
                                "id": "G2",
                                "expected_chunk_ids": ["cid-a", "cid-b"],
                                "question": "Cau hoi 2?",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_eval_dataset(path)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(
                loaded[0].expected_chunks,
                (ChunkRef("01_policy.pdf", 2), ChunkRef("02_other.pdf", 5)),
            )
            self.assertTrue(loaded[0].has_chunk_labels)
            self.assertEqual(loaded[1].expected_chunk_ids, ("cid-a", "cid-b"))

    def test_load_dataset_rejects_mixing_chunk_ids_and_chunk_refs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mixed.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "id": "M1",
                            "source_doc": "01_policy.pdf",
                            "expected_chunk_ids": ["cid-1"],
                            "expected_chunks": ["01_policy.pdf#1"],
                            "question": "Mixed?",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "cannot specify both"):
                load_eval_dataset(path)


class TestRagEvaluationMetrics(unittest.TestCase):
    def test_compute_ranking_metrics_slices_before_deduping(self) -> None:
        # Four chunks from doc_1 occupy ranks 1..4; relevant doc_2 is at rank 5.
        ranked_docs = ["doc_1", "doc_1", "doc_1", "doc_1", "doc_2"]
        metrics = compute_ranking_metrics(ranked_docs, {"doc_2"}, k_values=(1, 3, 5))

        self.assertEqual(metrics[1]["hit_rate"], 0.0)
        self.assertEqual(metrics[3]["hit_rate"], 0.0)
        self.assertEqual(metrics[3]["recall"], 0.0)
        self.assertEqual(metrics[3]["mrr"], 0.0)

        self.assertEqual(metrics[5]["hit_rate"], 1.0)
        self.assertEqual(metrics[5]["recall"], 1.0)
        self.assertAlmostEqual(metrics[5]["precision"], 0.2)
        self.assertAlmostEqual(metrics[5]["mrr"], 0.2)
        self.assertAlmostEqual(metrics[5]["ndcg"], (1.0 / math.log2(6)) / (1.0 / math.log2(2)))

    def test_compute_ranking_metrics_dedupes_within_top_k_window(self) -> None:
        # Duplicate relevant item inside Top-3 should only be credited once at its first rank.
        ranked = ["a", "a", "b", "c", "d"]
        relevant = {"a", "b"}
        metrics = compute_ranking_metrics(ranked, relevant, k_values=(2, 3))

        self.assertEqual(metrics[2]["hit_rate"], 1.0)
        self.assertAlmostEqual(metrics[2]["recall"], 0.5)
        self.assertAlmostEqual(metrics[2]["precision"], 0.5)
        self.assertAlmostEqual(metrics[2]["mrr"], 1.0)

        expected_dcg_3 = (1.0 / math.log2(2)) + (1.0 / math.log2(4))
        expected_idcg_3 = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
        self.assertAlmostEqual(metrics[3]["recall"], 1.0)
        self.assertAlmostEqual(metrics[3]["ndcg"], expected_dcg_3 / expected_idcg_3)

    def test_evaluate_retrieval_chunk_doc_and_reranker_fallback(self) -> None:
        q1 = EvalQuestion(
            question_id="Q1",
            question="Cau 1",
            category="Core",
            expected_docs=("01_policy.pdf",),
            expected_chunks=(ChunkRef("01_policy.pdf", 4), ChunkRef("01_policy.pdf", 7)),
        )
        q2 = EvalQuestion(
            question_id="Q2",
            question="Cau 2",
            category="Multi",
            expected_docs=("02_electronics.pdf",),
            expected_chunk_ids=("chunk-target-9",),
        )

        # Q1 gets right doc at rank 1 (wrong chunk_index 1) and right chunk 4 at rank 2, misses chunk 7.
        r1 = {
            "input": {"status_worthy": ["GraphRag"]},
            "output": {
                "rag_documents": [
                    {
                        "doc_id": "doc_1",
                        "chunk_id": "c1",
                        "chunk_index": 1,
                        "score": 0.016,
                        "rerank_score": 0.92,
                    },
                    {
                        "doc_id": "doc_1",
                        "chunk_id": "c4",
                        "chunk_index": 4,
                        "score": 0.032,
                        "rerank_score": 0.81,
                    },
                ]
            },
        }
        # Q2 misses chunk-target-9 completely and has no rerank_score (simulates reranker fallback).
        r2 = {
            "input": {"status_worthy": ["Normal"]},
            "output": {
                "rag_documents": [
                    {
                        "doc_id": "doc_1",
                        "chunk_id": "c0",
                        "chunk_index": 0,
                        "score": 0.02,
                        "rerank_score": None,
                    }
                ]
            },
        }

        report = evaluate_retrieval(
            [(q1, r1), (q2, r2)],
            doc_source_names={"doc_1": "01_policy.pdf", "doc_2": "02_electronics.pdf"},
            k_values=(1, 2),
            reranker_enabled=True,
        )

        self.assertEqual(report["chunk"]["evaluated_queries"], 2)
        self.assertEqual(report["doc"]["evaluated_queries"], 2)
        self.assertEqual(report["routing_counts"], {"GraphRag": 1, "Normal": 1})
        self.assertEqual(report["per_query"][0]["status_worthy"], ["GraphRag"])
        self.assertEqual(report["per_query"][1]["status_worthy"], ["Normal"])
        self.assertAlmostEqual(report["chunk"]["metrics_by_k"]["1"]["hit_rate"], 0.0)
        self.assertAlmostEqual(report["chunk"]["metrics_by_k"]["2"]["hit_rate"], 0.5)
        self.assertAlmostEqual(report["chunk"]["metrics_by_k"]["2"]["recall"], 0.25)
        self.assertAlmostEqual(report["chunk"]["metrics_by_k"]["2"]["mrr"], 0.25)
        self.assertAlmostEqual(report["doc"]["metrics_by_k"]["1"]["hit_rate"], 0.5)

        self.assertEqual(report["reranker_fallback_count"], 1)
        self.assertEqual(report["reranker_fallback_queries"], ["Q2"])
        self.assertEqual(report["per_query"][0]["retrieved_top"][0]["rerank_score"], 0.92)
        self.assertEqual(report["per_query"][0]["missed_expected_chunks"], ["01_policy.pdf#7"])
        self.assertEqual(report["per_query"][1]["missed_expected_chunks"], ["chunk-target-9"])

        report["config"] = {
            "merchant_id": "shopviet_default",
            "dataset": "test.json",
            "embedding_model": "BAAI/bge-m3",
            "query_classification": True,
            "reranker": True,
            "hyde": False,
            "query_rewriting": False,
            "graph_rag": True,
        }
        rendered = format_evaluation_report(report)
        self.assertIn("classify=ON", rendered)
        self.assertIn("Routing (status_worthy): GraphRag=1, Normal=1", rendered)
        self.assertIn("CHUNK-LEVEL METRICS", rendered)
        self.assertIn("DOCUMENT-LEVEL METRICS", rendered)
        self.assertIn("CANH BAO: 1/2 cau bi reranker fallback ve RRF (Q2)", rendered)
        self.assertIn("Q2 [doc MISS]: thieu [chunk-target-9]", rendered)


class TestQueryContextAndExporter(unittest.TestCase):
    def test_retrieval_context_exposes_chunk_index_and_rerank_score(self) -> None:
        result = RetrieveResult(
            rag_doc=[
                RetrievalResult(
                    hit=SearchHit(
                        doc_id="doc_1",
                        version=2,
                        chunk_id="cid-1",
                        chunk_index=7,
                        text="Noi dung chunk 7",
                        score=0.91,
                        metadata={},
                    ),
                    score=0.032,
                    keyword_score=None,
                    vector_score=0.91,
                    rerank_score=0.95,
                )
            ]
        )
        _, rag_sources, _ = _retrieval_context(result)
        self.assertEqual(rag_sources[0]["chunk_id"], "cid-1")
        self.assertEqual(rag_sources[0]["chunk_index"], 7)
        self.assertEqual(rag_sources[0]["rerank_score"], 0.95)

    def test_collect_published_chunks_filters_and_sorts(self) -> None:
        class FakeQdrantClient:
            def __init__(self) -> None:
                self.calls = 0

            def scroll(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return (
                        [
                            SimpleNamespace(
                                id="pt-2",
                                payload={
                                    "doc_id": "doc_1",
                                    "version": 2,
                                    "chunk_index": 2,
                                    "chunk_id": "cid-2",
                                    "section": "Muc 2",
                                    "text": "Doan thu hai",
                                },
                            ),
                            SimpleNamespace(
                                id="pt-stale",
                                payload={
                                    "doc_id": "doc_1",
                                    "version": 1,
                                    "chunk_index": 0,
                                    "chunk_id": "cid-old",
                                    "text": "Old version",
                                },
                            ),
                        ],
                        "cursor-1",
                    )
                return (
                    [
                        SimpleNamespace(
                            id="pt-1",
                            payload={
                                "doc_id": "doc_1",
                                "version": 2,
                                "chunk_index": 0,
                                "chunk_id": "cid-0",
                                "text": "Doan dau tien",
                            },
                        )
                    ],
                    None,
                )

        chunks = collect_published_chunks(
            FakeQdrantClient(),
            collection_name="embedding_documents",
            merchant_id="shopviet_default",
            published_docs={"doc_1": {"version": 2, "source_name": "01_policy.pdf"}},
        )
        self.assertEqual([c["chunk_index"] for c in chunks], [0, 2])
        self.assertEqual(chunks[0]["chunk_id"], "cid-0")
        self.assertEqual(chunks[1]["section"], "Muc 2")


class TestRagEvaluationRunner(unittest.TestCase):
    def test_doc_diversity_cap_limits_per_doc_and_backfills(self) -> None:
        def _make_item(doc_id: str, chunk_index: int, score: float) -> RetrievalResult:
            return RetrievalResult(
                hit=SearchHit(
                    doc_id=doc_id,
                    version=1,
                    chunk_id=f"{doc_id}#{chunk_index}",
                    chunk_index=chunk_index,
                    text="text",
                    score=score,
                    metadata={},
                ),
                score=score,
                keyword_score=None,
                vector_score=score,
            )

        candidates = [
            _make_item("doc_1", 0, 0.99),
            _make_item("doc_1", 1, 0.98),
            _make_item("doc_1", 2, 0.97),
            _make_item("doc_1", 3, 0.96),
            _make_item("doc_2", 0, 0.95),
            _make_item("doc_3", 0, 0.94),
        ]
        # Cap=2, limit=4: picks doc_1#0, doc_1#1, doc_2#0, doc_3#0
        capped = RetrievalPipeline._apply_doc_diversity_cap(
            candidates, limit=4, max_chunks_per_doc=2
        )
        self.assertEqual(
            [item.hit.chunk_id for item in capped],
            ["doc_1#0", "doc_1#1", "doc_2#0", "doc_3#0"],
        )

        # Backfill when total distinct docs cannot fill limit=5 with cap=2
        backfilled = RetrievalPipeline._apply_doc_diversity_cap(
            candidates[:5], limit=5, max_chunks_per_doc=2
        )
        self.assertEqual(
            [item.hit.chunk_id for item in backfilled],
            ["doc_1#0", "doc_1#1", "doc_2#0", "doc_1#2", "doc_1#3"],
        )

        # None disables cap
        uncapped = RetrievalPipeline._apply_doc_diversity_cap(
            candidates, limit=4, max_chunks_per_doc=None
        )
        self.assertEqual(
            [item.hit.chunk_id for item in uncapped],
            ["doc_1#0", "doc_1#1", "doc_1#2", "doc_1#3"],
        )

    def test_query_classifier_multidoc_and_pipeline_conditional_cap(self) -> None:
        classifier = QueryClassifier()
        self.assertIn(
            "MultiDoc",
            classifier.classify("So sánh thời hạn hoàn trả giữa hàng hóa và thời trang?").status_worthy,
        )
        self.assertIn(
            "MultiDoc",
            classifier.classify("Khác nhau giữa v1 và v2 là gì?").status_worthy,
        )
        self.assertIn(
            "MultiDoc",
            classifier.classify("Tổng hợp quy định đổi trả của các ngành hàng").status_worthy,
        )
        self.assertNotIn(
            "MultiDoc",
            classifier.classify("Tôi mua tai nghe bị lỗi sau 5 ngày có được hoàn tiền không?").status_worthy,
        )

        class FakeLlm:
            def generate(self, prompt: str, *, max_tokens: int, timeout_seconds: float) -> str:
                return '{"status_worthy": ["MultiDoc"]}'

        llm_classifier = QueryClassifier(generator=FakeLlm())
        self.assertIn("MultiDoc", llm_classifier.classify("Quy dinh doi tra").status_worthy)

        # Verify RetrievalPipeline.search() caps ONLY when MultiDoc is present in status_worthy
        def _hybrid_hit(doc_id: str, chunk_index: int, score: float) -> HybridSearchResult:
            return HybridSearchResult(
                hit=SearchHit(
                    doc_id=doc_id,
                    version=1,
                    chunk_id=f"{doc_id}#{chunk_index}",
                    chunk_index=chunk_index,
                    text="text",
                    score=score,
                    metadata={"merchant_id": "shopviet_default"},
                ),
                score=score,
                keyword_score=score,
                vector_score=score,
            )

        fake_hybrid = MagicMock()
        fake_hybrid.rrf_k = 60
        fake_hybrid.oversample_factor = 4
        fake_hybrid.timings = MagicMock()
        fake_hybrid.keyword_backend = MagicMock(tokenizer=None)
        fake_hybrid.search.return_value = [
            _hybrid_hit("doc_1", 0, 0.99),
            _hybrid_hit("doc_1", 1, 0.98),
            _hybrid_hit("doc_1", 2, 0.97),
            _hybrid_hit("doc_2", 0, 0.96),
        ]
        fake_encoder = MagicMock()
        fake_encoder.encode.return_value = [0.0] * 1024

        pipeline = RetrievalPipeline(
            hybrid_search=fake_hybrid,
            vector_backend=MagicMock(),
            query_encoder=fake_encoder,
            published_versions_loader=lambda _m: {"doc_1": 1, "doc_2": 1},
            max_chunks_per_doc=1,
        )

        normal_results = pipeline.search(
            Query(query="Cau don gian", status_worthy=["Normal"]),
            limit=3,
            merchant_id="shopviet_default",
        )
        self.assertEqual(
            [r.hit.chunk_id for r in normal_results],
            ["doc_1#0", "doc_1#1", "doc_1#2"],
        )

        multidoc_results = pipeline.search(
            Query(query="So sánh 2 chính sách", status_worthy=["MultiDoc"]),
            limit=3,
            merchant_id="shopviet_default",
        )
        self.assertEqual(
            [r.hit.chunk_id for r in multidoc_results],
            ["doc_1#0", "doc_2#0", "doc_1#1"],
        )

    def test_resolve_eval_settings_overrides(self) -> None:
        base = RetrievalSettings(
            enable_reranker=False,
            enable_query_classification=True,
            enable_query_rewriting=True,
            enable_hyde=True,
            max_chunks_per_doc=3,
        )
        effective = resolve_eval_settings(
            base,
            reranker_override="on",
            disable_llm_augmentations=True,
            max_chunks_per_doc=2,
        )
        self.assertTrue(effective.enable_reranker)
        self.assertFalse(effective.enable_query_classification)
        self.assertFalse(effective.enable_query_rewriting)
        self.assertFalse(effective.enable_hyde)
        self.assertEqual(effective.max_chunks_per_doc, 2)
        self.assertFalse(base.enable_reranker)

        disabled_cap = resolve_eval_settings(base, max_chunks_per_doc=0)
        self.assertIsNone(disabled_cap.max_chunks_per_doc)

    def test_parse_k_list_and_runner_cli_preloads_models_without_llm_or_graph(self) -> None:
        self.assertEqual(parse_k_list("5, 1, 3, 5"), (1, 3, 5))

        class FakeRuntime:
            def __init__(self) -> None:
                self.calls: list[tuple[str, int, bool]] = []

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return None

            def get_doc_source_names(self, merchant_id: str) -> dict[str, str]:
                return {"doc_1": "01_policy.pdf"}

            def config_snapshot(self, *, merchant_id: str, limit: int, skip_generation: bool = True) -> dict:
                return {
                    "merchant_id": merchant_id,
                    "limit": limit,
                    "embedding_model": "BAAI/bge-m3",
                    "reranker": True,
                    "hyde": False,
                    "query_rewriting": False,
                    "graph_rag": False,
                    "answer_generation": not skip_generation,
                }

            def execute(
                self,
                query_text: str,
                *,
                merchant_id: str,
                limit: int = 5,
                skip_generation: bool = True,
            ) -> dict:
                self.calls.append((query_text, limit, skip_generation))
                return {
                    "output": {
                        "rag_documents": [
                            {
                                "doc_id": "doc_1",
                                "chunk_id": "cid-1",
                                "chunk_index": 1,
                                "score": 0.03,
                                "rerank_score": 0.91,
                                "text": "ok",
                            }
                        ]
                    }
                }

        questions = [
            EvalQuestion(
                question_id="Q1",
                question="Test?",
                expected_docs=("01_policy.pdf",),
                expected_chunks=(ChunkRef("01_policy.pdf", 1),),
            )
        ]
        runtime = FakeRuntime()
        report = run_evaluation(
            runtime=runtime,
            questions=questions,
            merchant_id="shopviet_default",
            dataset_label="test.json",
            k_values=(1, 3),
        )
        self.assertEqual(runtime.calls, [("Test?", 3, True)])
        self.assertEqual(report["chunk"]["metrics_by_k"]["1"]["hit_rate"], 1.0)
        self.assertEqual(report["chunk"]["metrics_by_k"]["1"]["mrr"], 1.0)
        self.assertEqual(report["reranker_fallback_count"], 0)

        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "dataset.json"
            out_path = Path(directory) / "report.json"
            dataset_path.write_text(
                json.dumps(
                    [
                        {
                            "id": "Q1",
                            "source_doc": "01_policy.pdf",
                            "expected_chunks": ["01_policy.pdf#1"],
                            "question": "Test?",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            fake_encoder = MagicMock()
            fake_reranker = MagicMock()
            with (
                patch("evaluation.rag.runner.configure_logging"),
                patch(
                    "evaluation.rag.runner.get_retrieval_settings",
                    return_value=RetrievalSettings(enable_reranker=False),
                ),
                patch(
                    "evaluation.rag.runner.load_retrieval_models",
                    return_value=(fake_encoder, fake_reranker, {}),
                ) as mock_load_models,
                patch("evaluation.rag.runner.QueryRuntime", return_value=FakeRuntime()) as mock_runtime_cls,
            ):
                exit_code = runner_main(
                    [
                        "--merchant-id",
                        "shopviet_default",
                        "--dataset",
                        str(dataset_path),
                        "--k",
                        "1,3",
                        "--reranker",
                        "on",
                        "--disable-llm-augmentations",
                        "--output",
                        str(out_path),
                    ]
                )
            self.assertEqual(exit_code, 0)
            mock_load_models.assert_called_once()
            loaded_settings = mock_load_models.call_args.args[0]
            self.assertTrue(loaded_settings.enable_reranker)
            runtime_kwargs = mock_runtime_cls.call_args.kwargs
            self.assertIs(runtime_kwargs["query_encoder"], fake_encoder)
            self.assertIs(runtime_kwargs["reranker"], fake_reranker)
            self.assertFalse(runtime_kwargs["enable_llm"])
            self.assertFalse(runtime_kwargs["enable_graph"])
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["chunk"]["metrics_by_k"]["1"]["recall"], 1.0)
            self.assertEqual(saved["reranker_fallback_count"], 0)
