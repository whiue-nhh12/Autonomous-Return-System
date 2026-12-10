from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts import measure
from scripts.measure import (
    BenchmarkQuestion,
    build_report,
    diagnose_bottlenecks,
    evaluate_retrieval_quality,
    load_questions,
    percentile,
    render_report,
    summarize_series,
)


def _fake_run_result(
    *,
    query: str = "test query",
    total_ms: float = 350.0,
    embed_ms: float = 200.0,
    es_ms: float = 100.0,
    qdrant_ms: float = 40.0,
    manifest_ms: float = 5.0,
    gen_ms: float = 0.0,
    doc_ids: tuple[str, ...] = ("doc_1",),
) -> dict:
    return {
        "input": {
            "query": query,
            "status_worthy": ["Normal"],
            "bm25_tokens": ["test", "query"],
            "graph_query": None,
        },
        "output": {
            "response": "" if gen_ms == 0 else "answer",
            "score": 0.85,
            "rag_documents": [
                {
                    "source": f"RAG-{idx}",
                    "doc_id": doc_id,
                    "version": 1,
                    "chunk_id": f"c-{idx}",
                    "score": 0.85,
                    "text": "snippet",
                }
                for idx, doc_id in enumerate(doc_ids, start=1)
            ],
            "graph_documents": [],
        },
        "timings_ms": {
            "query_preparation": 2.0,
            "retrieval": embed_ms + es_ms + manifest_ms,
            "context_building": 0.5,
            "answer_generation": gen_ms,
            "total": total_ms,
        },
        "retrieval_timings_ms": {
            "query.classification": 0.5,
            "query.tokenization": 1.5,
            "manifest.load_published_versions": manifest_ms,
            "embedding.query": embed_ms,
            "search.keyword": es_ms,
            "search.vector": qdrant_ms,
            "search.hybrid_fusion": 0.2,
            "search.hybrid_wall": es_ms + 0.5,
        },
    }


class TestMeasureScript(unittest.TestCase):
    def test_percentile_and_summarize_series(self) -> None:
        self.assertEqual(percentile([], 50), 0.0)
        self.assertEqual(percentile([42.0], 95), 42.0)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0], 50), 25.0)
        summary = summarize_series([100.0, 200.0, 300.0, 400.0])
        self.assertEqual(summary["avg"], 250.0)
        self.assertEqual(summary["p50"], 250.0)
        self.assertEqual(summary["min"], 100.0)
        self.assertEqual(summary["max"], 400.0)
        self.assertGreater(summary["p95"], 350.0)

    def test_load_questions_supports_sample_schema_and_limits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "id": "Q01",
                            "question": "Cau hoi 1?",
                            "source_doc": "01_policy.pdf",
                            "category": "Core",
                        },
                        "Cau hoi 2?",
                    ]
                ),
                encoding="utf-8",
            )
            all_q = load_questions(path)
            self.assertEqual(len(all_q), 2)
            self.assertEqual(all_q[0].question_id, "Q01")
            self.assertEqual(all_q[0].source_doc, "01_policy.pdf")
            self.assertEqual(all_q[1].question, "Cau hoi 2?")
            self.assertEqual(len(load_questions(path, max_questions=1)), 1)

    def test_diagnose_bottlenecks_and_hit_at_k(self) -> None:
        cold = _fake_run_result(total_ms=2800.0, embed_ms=2100.0, es_ms=420.0, qdrant_ms=100.0, manifest_ms=140.0)
        warm = _fake_run_result(total_ms=330.0, embed_ms=220.0, es_ms=95.0, qdrant_ms=40.0, manifest_ms=60.0)
        q1 = BenchmarkQuestion("Q01", "q1", source_doc="01_policy.pdf")
        q2 = BenchmarkQuestion("Q02", "q2", source_doc="02_missing.pdf")

        report = build_report(
            config={
                "merchant_id": "shopviet_default",
                "limit": 5,
                "embedding_model": "BAAI/bge-m3",
                "llm_provider": "genai",
                "llm_model": "gemini-3.5-flash-lite",
                "query_classification": False,
                "query_rewriting": False,
                "hyde": False,
                "reranker": False,
                "graph_rag": True,
                "answer_generation": False,
            },
            startup_timings_ms={"load_embedding_model": 1000.0, "clients_total": 500.0, "total": 1500.0},
            cold_entry=(q1, cold),
            warm_entries=[(q2, warm)],
            doc_source_names={"doc_1": "01_policy.pdf"},
            multi_question_mode=True,
        )

        findings = diagnose_bottlenecks(report["cold_timings_ms"], report["warm_timings_ms"])
        joined = "\n".join(findings)
        self.assertIn("Embedding query", joined)
        self.assertIn("Elasticsearch", joined)
        self.assertIn("song song", joined)
        self.assertIn("Cold", joined)

        quality = evaluate_retrieval_quality([(q1, cold), (q2, warm)], {"doc_1": "01_policy.pdf"})
        self.assertEqual(quality["doc_hit_at_k"], {"matched": 1, "total": 2, "rate_pct": 50.0})

        rendered = render_report(report)
        self.assertIn("=== 1. CẤU HÌNH ĐANG ĐO ===", rendered)
        self.assertIn("=== 3. TỔNG QUAN REQUEST", rendered)
        self.assertIn("Doc Hit@5", rendered)

    def test_main_default_disables_setprofile_and_supports_profile_opt_in(self) -> None:
        class FakeRuntime:
            def __init__(self, *args, **kwargs):
                self.startup_timings_ms = {"clients_total": 120.0, "connect_elasticsearch": 80.0}
                self.calls: list[tuple[str, bool]] = []

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return None

            def get_doc_source_names(self, merchant_id: str) -> dict[str, str]:
                return {"doc_1": "01_policy.pdf"}

            def config_snapshot(self, *, merchant_id: str, limit: int, skip_generation: bool = False) -> dict:
                return {
                    "merchant_id": merchant_id,
                    "limit": limit,
                    "embedding_model": "BAAI/bge-m3",
                    "llm_provider": "genai",
                    "llm_model": "gemini-3.5-flash-lite",
                    "query_classification": False,
                    "query_rewriting": False,
                    "hyde": False,
                    "reranker": False,
                    "graph_rag": True,
                    "answer_generation": not skip_generation,
                }

            def execute(self, query_text: str, *, merchant_id: str, limit: int = 5, skip_generation: bool = False):
                self.calls.append((query_text, skip_generation))
                return _fake_run_result(query=query_text, total_ms=300.0 if len(self.calls) > 1 else 1500.0)

        fake_runtime = FakeRuntime()
        with (
            patch.object(measure, "configure_logging"),
            patch.object(measure, "get_retrieval_settings", return_value=MagicMock(enable_reranker=False)),
            patch.object(
                measure,
                "_load_models",
                return_value=(MagicMock(), None, {"load_embedding_model": 500.0}),
            ),
            patch.object(measure, "QueryRuntime", return_value=fake_runtime),
            patch.object(measure.sys, "setprofile") as mock_sys_profile,
            patch.object(measure, "setprofile") as mock_thread_profile,
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = measure.main(["--merchant-id", "shopviet_default", "--runs", "2", "--skip-generation", "--json"])

        self.assertEqual(code, 0)
        mock_sys_profile.assert_not_called()
        mock_thread_profile.assert_not_called()
        # 1 cold + 2 warm = 3 calls, all with skip_generation=True
        self.assertEqual(len(fake_runtime.calls), 3)
        self.assertTrue(all(skipped for _, skipped in fake_runtime.calls))
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["counts"], {"cold_runs": 1, "warm_runs": 2, "unique_questions": 1})

        # Now verify --profile-functions runs 1 extra profiled pass and cleans up setprofile.
        profile_runtime = FakeRuntime()
        with (
            patch.object(measure, "configure_logging"),
            patch.object(measure, "get_retrieval_settings", return_value=MagicMock(enable_reranker=False)),
            patch.object(
                measure,
                "_load_models",
                return_value=(MagicMock(), None, {"load_embedding_model": 500.0}),
            ),
            patch.object(measure, "QueryRuntime", return_value=profile_runtime),
            patch.object(measure.sys, "setprofile") as mock_sys_profile,
            patch.object(measure, "setprofile") as mock_thread_profile,
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = measure.main(
                    ["--merchant-id", "shopviet_default", "--runs", "1", "--skip-generation", "--profile-functions"]
                )

        self.assertEqual(code, 0)
        # 1 cold + 1 warm + 1 profiled pass = 3 calls
        self.assertEqual(len(profile_runtime.calls), 3)
        self.assertEqual(mock_sys_profile.call_count, 2)
        self.assertIsNone(mock_sys_profile.call_args_list[-1].args[0])
        self.assertEqual(mock_thread_profile.call_count, 2)
        self.assertIsNone(mock_thread_profile.call_args_list[-1].args[0])

    def test_reranker_cli_flag_overrides_settings_for_measure_and_query(self) -> None:
        import sys

        from rag.retrieval.config import RetrievalSettings
        from scripts import query as query_script

        base_settings = RetrievalSettings(enable_reranker=False)
        captured_measure_settings = []

        class FakeRuntime:
            def __init__(self) -> None:
                self.startup_timings_ms = {"clients_total": 10.0}

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def get_doc_source_names(self, _merchant_id: str) -> dict[str, str]:
                return {}

            def config_snapshot(self, *, merchant_id: str, limit: int, skip_generation: bool = False):
                return {
                    "merchant_id": merchant_id,
                    "limit": limit,
                    "skip_generation": skip_generation,
                    "reranker": True,
                    "query_classification": True,
                    "query_rewriting": True,
                    "hyde": True,
                    "graph_rag": True,
                    "max_chunks_per_doc": 3,
                }

            def execute(self, query_text: str, *, merchant_id: str, limit: int = 5, skip_generation: bool = False):
                del merchant_id, limit, skip_generation
                return _fake_run_result(query=query_text, total_ms=250.0)

        def fake_load_models(settings):
            captured_measure_settings.append(settings)
            return MagicMock(), MagicMock(), {"load_embedding_model": 100.0, "load_reranker": 200.0}

        with (
            patch.object(measure, "configure_logging"),
            patch.object(measure, "get_retrieval_settings", return_value=base_settings),
            patch.object(measure, "_load_models", side_effect=fake_load_models),
            patch.object(measure, "QueryRuntime", return_value=FakeRuntime()) as mock_runtime,
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = measure.main(["--merchant-id", "shopviet_default", "--reranker", "on", "--runs", "0", "--json"])

        self.assertEqual(code, 0)
        self.assertTrue(captured_measure_settings[0].enable_reranker)
        self.assertTrue(mock_runtime.call_args.kwargs["retrieval_settings"].enable_reranker)

        with (
            patch.object(query_script, "configure_logging"),
            patch.object(query_script, "get_retrieval_settings", return_value=base_settings),
            patch.object(query_script, "run_query", return_value=({"input": {"query": "q", "status_worthy": [], "bm25_tokens": []}, "output": {"response": "ok", "score": 0.5, "rag_documents": [], "graph_documents": []}, "timings_ms": {"initialization": 0, "query_preparation": 0, "retrieval": 0, "context_building": 0, "answer_generation": 0, "total": 0}}, 0.0)) as mock_run_query,
            patch.object(sys, "argv", ["scripts.query", "--merchant-id", "shopviet_default", "--reranker", "on", "--json", "test?"]),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                q_code = query_script.main()

        self.assertEqual(q_code, 0)
        self.assertTrue(mock_run_query.call_args.kwargs["retrieval_settings"].enable_reranker)


if __name__ == "__main__":
    unittest.main()
