import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import SecretStr

from evaluation.rag.answer_eval import (
    JudgeSettings,
    _AnswerEvalCheckpoint,
    build_context_entries,
    compute_cosine_similarity,
    compute_number_recall,
    create_judge_generator,
    evaluate_answers,
    evaluate_citations,
    extract_policy_numbers,
    format_answer_eval_report,
    judge_single_answer,
    load_judged_entries_from_report,
    load_predictions_for_rejudge,
    parse_judge_json,
    resolve_checkpoint_path,
    write_csv_report,
)
from evaluation.rag.answer_eval import (
    main as answer_eval_main,
)
from evaluation.rag.dataset import ChunkRef, EvalQuestion
from rag.retrieval.config import RetrievalSettings
from scripts.query import _create_text_generator as create_query_generator


class _StubEncoder:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping
        self.calls: list[str] = []

    def encode(self, text: str) -> list[float]:
        self.calls.append(text)
        return self.mapping.get(text, [1.0, 0.0])


class _StubJudge:
    def __init__(self, responses: list[str | Exception]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, max_tokens: int, timeout_seconds: float) -> str:
        self.prompts.append(prompt)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class TestPolicyHygieneMetrics(unittest.TestCase):
    def test_extract_policy_numbers_normalizes_currency_and_ignores_ids(self):
        text = (
            "1. Theo CS-01 (v2), don ORD-123 tren 2 trieu hoac 500k duoc hoan 100% "
            "trong 5 ngay lam viec [RAG-1, GRAPH-2]."
        )
        numbers = extract_policy_numbers(text)
        self.assertEqual(numbers, {"2000000", "500000", "100%", "5"})

    def test_number_recall_matches_equivalent_vietnamese_currency_forms(self):
        reference = "Hoan 100% trong 5 ngay cho don <= 500.000 VND va bat buoc video tren 2.000.000 VND."
        answer = "Khach duoc hoan 100% trong 5 ngay voi don duoi 500k; tren 2 trieu phai co video."
        result = compute_number_recall(answer, reference)
        self.assertEqual(result["number_recall"], 1.0)
        self.assertEqual(result["missing_numbers"], [])

    def test_number_recall_flags_missing_thresholds(self):
        reference = "Giao tre > 45 phut hoac don <= 500.000 VND duoc duyet tu dong."
        answer = "Giao tre se duoc hoan tien tu dong."
        result = compute_number_recall(answer, reference)
        self.assertEqual(result["number_recall"], 0.0)
        self.assertEqual(result["missing_numbers"], ["45", "500000"])

    def test_evaluate_citations_supports_grouped_and_catches_fabricated_indices(self):
        valid = evaluate_citations(
            "Quy dinh neu ro tai [RAG-1, RAG-3] va luat [GRAPH-1].",
            rag_count=3,
            graph_count=1,
        )
        self.assertTrue(valid["citation_present"])
        self.assertTrue(valid["citation_valid"])
        self.assertEqual(valid["cited_sources"], ["RAG-1", "RAG-3", "GRAPH-1"])

        fabricated = evaluate_citations(
            "Can cu [RAG-5] va [GRAPH-1].",
            rag_count=2,
            graph_count=0,
        )
        self.assertTrue(fabricated["citation_present"])
        self.assertFalse(fabricated["citation_valid"])
        self.assertEqual(fabricated["invalid_citations"], ["RAG-5", "GRAPH-1"])

    def test_cosine_similarity_bounds(self):
        self.assertEqual(compute_cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertEqual(compute_cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertEqual(compute_cosine_similarity([1.0, 0.0], [-1.0, 0.0]), 0.0)


class TestJudgeAndEvaluationPipeline(unittest.TestCase):
    def test_parse_judge_json_handles_markdown_fence_and_clamps_scores(self):
        raw = """```json
        {
          "faithfulness": 1.2,
          "answer_correctness": 0.9,
          "answer_relevancy": 0.85,
          "context_sufficiency": 1.0,
          "verdict": "PASS",
          "hallucinated_claims": [],
          "missing_facts": [],
          "numeric_or_policy_errors": [],
          "rationale": "Tra loi chinh xac va day du."
        }
        ```"""
        parsed = parse_judge_json(raw)
        self.assertEqual(parsed["faithfulness"], 1.0)
        self.assertEqual(parsed["verdict"], "PASS")
        self.assertEqual(parsed["rationale"], "Tra loi chinh xac va day du.")

    def test_judge_single_answer_retries_on_transient_failure(self):
        stub = _StubJudge(
            [
                RuntimeError("429 Too Many Requests"),
                json.dumps(
                    {
                        "faithfulness": 0.9,
                        "answer_correctness": 0.85,
                        "answer_relevancy": 0.9,
                        "context_sufficiency": 1.0,
                        "verdict": "PASS",
                        "hallucinated_claims": [],
                        "missing_facts": [],
                        "numeric_or_policy_errors": [],
                        "rationale": "OK",
                    }
                ),
            ]
        )
        with patch("evaluation.rag.answer_eval.sleep") as mock_sleep:
            result = judge_single_answer(
                stub,
                question="Test?",
                answer="Answer",
                reference="Answer",
                contexts=["[RAG-1] Answer"],
                max_retries=2,
                retry_backoff_seconds=1.5,
            )
        mock_sleep.assert_called_once_with(1.5)
        self.assertEqual(result["verdict"], "PASS")

    def test_evaluate_answers_combines_rag_and_graph_and_supports_offline_rejudge(self):
        q1 = EvalQuestion(
            question_id="Q16",
            question="Doi y don 400.000 VND co mat phi ship khong?",
            category="Fee Structure Logic",
            expected_docs=("01_thuong_mai_dien_tu_hang_hoa.pdf",),
            expected_chunks=(ChunkRef("01_thuong_mai_dien_tu_hang_hoa.pdf", 6),),
            sample_answer="Hoan 100%, khach chiu phi ship, duyet tu dong trong 5 ngay cho don <= 500.000 VND.",
        )
        q2 = EvalQuestion(
            question_id="Q65",
            question="Don tren 2 trieu can chung cu gi?",
            category="Evidence & Approval Workflow",
            expected_docs=("35_quy_dinh.pdf",),
            expected_chunks=(ChunkRef("35_quy_dinh.pdf", 5),),
            sample_answer="Bat buoc video mo hang voi don tren 2.000.000 VND.",
        )
        run1 = {
            "input": {"query": q1.question, "status_worthy": ["GraphRag"]},
            "output": {
                "response": "Hoan 100%, khach chiu phi ship, duyet tu dong trong 5 ngay cho don <= 500k [RAG-1, GRAPH-1].",
                "rag_documents": [
                    {
                        "source": "RAG-1",
                        "doc_id": "doc-01",
                        "chunk_id": "c1",
                        "chunk_index": 6,
                        "score": 0.9,
                        "rerank_score": 2.5,
                        "text": "Doi y: hoan 100%, khach chiu phi ship, 5 ngay, tu dong <= 500.000 VND.",
                    }
                ],
                "graph_documents": [
                    {
                        "source": "GRAPH-1",
                        "rule": {"id": "r1", "who_pay_ship": "customer", "window_max": 5},
                    }
                ],
            },
            "timings_ms": {"retrieval": 120.0, "answer_generation": 450.0, "total": 570.0},
        }
        run2 = {
            "input": {"query": q2.question, "status_worthy": ["Normal"]},
            "output": {
                "response": "Chi can anh chup man hinh [RAG-3].",
                "rag_documents": [
                    {
                        "source": "RAG-1",
                        "doc_id": "doc-35",
                        "chunk_id": "c2",
                        "chunk_index": 1,
                        "score": 0.5,
                        "rerank_score": 0.1,
                        "text": "Quy dinh chung ve chung cu.",
                    }
                ],
                "graph_documents": [],
            },
            "timings_ms": {"retrieval": 100.0, "answer_generation": 400.0, "total": 500.0},
        }

        contexts = build_context_entries(run1)
        self.assertEqual(len(contexts), 2)
        self.assertTrue(contexts[1].startswith("[GRAPH-1]"))

        judge = _StubJudge(
            [
                json.dumps(
                    {
                        "faithfulness": 1.0,
                        "answer_correctness": 1.0,
                        "answer_relevancy": 1.0,
                        "context_sufficiency": 1.0,
                        "verdict": "PASS",
                        "hallucinated_claims": [],
                        "missing_facts": [],
                        "numeric_or_policy_errors": [],
                        "rationale": "Chinh xac.",
                    }
                ),
                json.dumps(
                    {
                        "faithfulness": 0.2,
                        "answer_correctness": 0.1,
                        "answer_relevancy": 0.5,
                        "context_sufficiency": 0.2,
                        "verdict": "FAIL",
                        "hallucinated_claims": ["Chi can anh chup man hinh"],
                        "missing_facts": ["Video mo hang tren 2.000.000 VND"],
                        "numeric_or_policy_errors": ["Thieu nguong 2.000.000 VND"],
                        "rationale": "Sai quy dinh chung cu.",
                    }
                ),
            ]
        )
        encoder = _StubEncoder(
            {
                run1["output"]["response"]: [1.0, 0.0],
                q1.sample_answer: [1.0, 0.0],
                run2["output"]["response"]: [0.0, 1.0],
                q2.sample_answer: [1.0, 0.0],
            }
        )

        report = evaluate_answers(
            [(q1, run1), (q2, run2)],
            judge_generator=judge,
            judge_settings=JudgeSettings(_env_file=None),
            embedding_encoder=encoder,
            doc_source_names={
                "doc-01": "01_thuong_mai_dien_tu_hang_hoa.pdf",
                "doc-35": "35_quy_dinh.pdf",
            },
            k_values=(1, 3, 5),
            reranker_enabled=True,
        )

        # Ensure GRAPH-1 context was actually passed to the judge prompt for Q16.
        self.assertIn("[GRAPH-1]", judge.prompts[0])
        self.assertEqual(report["total_questions"], 2)
        summary = report["answer_metrics"]
        self.assertEqual(summary["faithfulness"], 0.6)
        self.assertEqual(summary["answer_correctness"], 0.55)
        self.assertEqual(summary["semantic_similarity"], 0.5)
        self.assertEqual(summary["number_recall"], 0.5)
        self.assertEqual(summary["citation_valid_rate"], 0.5)
        self.assertEqual(summary["verdict_counts"], {"FAIL": 1, "PASS": 1})
        self.assertEqual(report["latency_ms"]["retrieval_avg"], 110.0)
        self.assertIn("Fee Structure Logic", report["by_category"])

        formatted = format_answer_eval_report(report)
        self.assertIn("END-TO-END ANSWER METRICS (2 cau hoi)", formatted)
        self.assertIn("Q65 [FAIL]", formatted)

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "report.json"
            csv_path = Path(tmp) / "report.csv"
            pred_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
            write_csv_report(report, csv_path)

            loaded_runs, _ = load_predictions_for_rejudge(pred_path)
            self.assertEqual(len(loaded_runs), 2)
            self.assertEqual(loaded_runs[0][0].question_id, "Q16")
            self.assertEqual(len(loaded_runs[0][1]["output"]["graph_documents"]), 1)

            with csv_path.open("r", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["verdict"], "PASS")
            self.assertEqual(rows[1]["verdict"], "FAIL")


class TestGeneratorFactories(unittest.TestCase):
    def test_create_judge_generator_enables_json_mode_per_provider(self):
        groq_settings = JudgeSettings(
            _env_file=None,
            provider="groq",
            model="openai/gpt-oss-120b",
            api_key=SecretStr("groq-judge-key"),
            base_url=None,
            timeout_seconds=30.0,
        )
        with patch("evaluation.rag.answer_eval.GroqTextGenerator") as groq_cls:
            create_judge_generator(groq_settings, dotenv={})
        groq_cls.assert_called_once_with(
            model="openai/gpt-oss-120b",
            api_key="groq-judge-key",
            base_url=None,
            timeout_seconds=30.0,
            response_format={"type": "json_object"},
        )

        gemini_settings = JudgeSettings(
            _env_file=None,
            provider="genai",
            model="gemini-3.5-flash-lite",
            api_key=SecretStr("gemini-judge-key"),
            base_url=None,
            timeout_seconds=30.0,
        )
        with patch("evaluation.rag.answer_eval.GeminiTextGenerator") as gemini_cls:
            create_judge_generator(gemini_settings, dotenv={})
        gemini_cls.assert_called_once_with(
            model="gemini-3.5-flash-lite",
            api_key="gemini-judge-key",
            base_url=None,
            timeout_seconds=30.0,
            response_mime_type="application/json",
        )

    def test_query_runtime_generator_supports_groq(self):
        app_settings = SimpleNamespace(
            vlm_settings=SimpleNamespace(
                openai=SimpleNamespace(api_key=""),
                genai=SimpleNamespace(api_key=""),
            ),
            groq_api_key=SecretStr("groq-env-key"),
        )
        retrieval_settings = RetrievalSettings(
            _env_file=None,
            llm_provider="groq",
            llm_model="qwen/qwen3.8-27b",
            llm_api_key=None,
        )
        with patch("scripts.query.GroqTextGenerator") as groq_cls:
            create_query_generator(app_settings, retrieval_settings, {})
        groq_cls.assert_called_once_with(
            model="qwen/qwen3.8-27b",
            api_key="groq-env-key",
            base_url=None,
            timeout_seconds=25.0,
        )


class TestCheckpointAndResume(unittest.TestCase):
    def test_judge_single_answer_respects_retry_after_and_aborts_daily_limit(self):
        class RetryAfterError(RuntimeError):
            def __init__(self, msg: str):
                super().__init__(msg)
                self.status_code = 429

        stub = _StubJudge(
            [
                RetryAfterError("429 rate_limit_exceeded. Please try again in 5s."),
                json.dumps(
                    {
                        "faithfulness": 1.0,
                        "answer_correctness": 1.0,
                        "answer_relevancy": 1.0,
                        "context_sufficiency": 1.0,
                        "verdict": "PASS",
                        "hallucinated_claims": [],
                        "missing_facts": [],
                        "numeric_or_policy_errors": [],
                        "rationale": "OK",
                    }
                ),
            ]
        )
        with patch("evaluation.rag.answer_eval.sleep") as mock_sleep:
            result = judge_single_answer(
                stub,
                question="Test?",
                answer="OK",
                reference="OK",
                contexts=["[RAG-1] OK"],
                max_retries=2,
                retry_backoff_seconds=1.0,
            )
        mock_sleep.assert_called_once_with(6.0)
        self.assertEqual(result["verdict"], "PASS")

        daily_stub = _StubJudge(
            [RetryAfterError("429 tokens per day (TPD) exceeded. Please try again in 20m.")]
        )
        with (
            patch("evaluation.rag.answer_eval.sleep") as mock_sleep,
            self.assertRaisesRegex(RuntimeError, "tokens per day"),
        ):
            judge_single_answer(
                daily_stub,
                question="Test?",
                answer="OK",
                reference="OK",
                contexts=["[RAG-1] OK"],
                max_retries=3,
            )
        mock_sleep.assert_not_called()

    def test_checkpoint_persists_incremental_phase1_and_resumes_only_missing_or_error(self):
        q1 = EvalQuestion(question_id="Q01", question="Cau 1?", sample_answer="Dap 1")
        q2 = EvalQuestion(question_id="Q02", question="Cau 2?", sample_answer="Dap 2")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dataset_path = tmp_dir / "dataset.json"
            dataset_path.write_text(
                json.dumps(
                    [
                        {"id": "Q01", "question": "Cau 1?", "sample_answer": "Dap 1"},
                        {"id": "Q02", "question": "Cau 2?", "sample_answer": "Dap 2"},
                    ]
                ),
                encoding="utf-8",
            )
            out_path = tmp_dir / "report.json"
            ckpt_path = resolve_checkpoint_path(out_path, None)
            self.assertEqual(ckpt_path, out_path.with_name("report.checkpoint.json"))

            # Pre-populate checkpoint as if Q01 succeeded in Phase 1 + Phase 2,
            # while Q02 succeeded in Phase 1 but failed Judge (verdict=ERROR).
            ckpt = _AnswerEvalCheckpoint(ckpt_path, questions=[q1, q2])
            ckpt.record_prediction(
                "Q01",
                {
                    "input": {"query": "Cau 1?", "status_worthy": ["Normal"]},
                    "output": {
                        "response": "Dap 1 [RAG-1]",
                        "rag_documents": [{"source": "RAG-1", "doc_id": "d1", "chunk_id": "c1", "text": "Dap 1"}],
                        "graph_documents": [],
                    },
                    "timings_ms": {"retrieval": 100.0, "answer_generation": 200.0, "total": 300.0},
                },
            )
            ckpt.record_prediction(
                "Q02",
                {
                    "input": {"query": "Cau 2?", "status_worthy": ["Normal"]},
                    "output": {
                        "response": "Dap 2 [RAG-1]",
                        "rag_documents": [{"source": "RAG-1", "doc_id": "d2", "chunk_id": "c2", "text": "Dap 2"}],
                        "graph_documents": [],
                    },
                    "timings_ms": {"retrieval": 110.0, "answer_generation": 210.0, "total": 320.0},
                },
            )
            ckpt.record_judged_entry(
                {
                    "question_id": "Q01",
                    "category": None,
                    "question": "Cau 1?",
                    "sample_answer": "Dap 1",
                    "response": "Dap 1 [RAG-1]",
                    "answer_non_empty": True,
                    "rag_doc_count": 1,
                    "graph_doc_count": 0,
                    "status_worthy": ["Normal"],
                    "semantic_similarity": 1.0,
                    "citation_present": True,
                    "citation_valid": True,
                    "cited_sources": ["RAG-1"],
                    "invalid_citations": [],
                    "number_recall": 1.0,
                    "expected_numbers": ["1"],
                    "missing_numbers": [],
                    "faithfulness": 1.0,
                    "answer_correctness": 1.0,
                    "answer_relevancy": 1.0,
                    "context_sufficiency": 1.0,
                    "verdict": "PASS",
                    "hallucinated_claims": [],
                    "missing_facts": [],
                    "numeric_or_policy_errors": [],
                    "rationale": "OK",
                    "judge_error": None,
                    "execution_error": None,
                    "answer_quality_score": 1.0,
                    "timings_ms": {"retrieval": 100.0, "answer_generation": 200.0, "total": 300.0},
                    "rag_documents": [{"source": "RAG-1", "doc_id": "d1", "chunk_id": "c1", "text": "Dap 1"}],
                    "graph_documents": [],
                }
            )
            ckpt.record_judged_entry(
                {
                    "question_id": "Q02",
                    "verdict": "ERROR",
                    "judge_error": "429 rate limit",
                    "response": "Dap 2 [RAG-1]",
                    "rag_documents": [{"source": "RAG-1", "doc_id": "d2", "chunk_id": "c2", "text": "Dap 2"}],
                    "graph_documents": [],
                }
            )

            # Checkpoint itself must be directly loadable by --from-predictions / load_judged_entries.
            loaded_runs, _ = load_predictions_for_rejudge(ckpt_path)
            self.assertEqual(len(loaded_runs), 2)
            reusable = load_judged_entries_from_report(ckpt_path)
            self.assertEqual(set(reusable.keys()), {"Q01"})

            # Resume in live mode: should call runtime.execute 0 times and judge only Q02.
            fake_runtime = unittest.mock.MagicMock()
            fake_runtime.__enter__.return_value = fake_runtime
            fake_runtime.get_doc_source_names.return_value = {"d1": "a.pdf", "d2": "b.pdf"}
            fake_runtime.config_snapshot.return_value = {"merchant_id": "shopviet_default", "limit": 5}

            stub_judge = _StubJudge(
                [
                    json.dumps(
                        {
                            "faithfulness": 0.9,
                            "answer_correctness": 0.9,
                            "answer_relevancy": 0.9,
                            "context_sufficiency": 1.0,
                            "verdict": "PASS",
                            "hallucinated_claims": [],
                            "missing_facts": [],
                            "numeric_or_policy_errors": [],
                            "rationale": "OK Q02",
                        }
                    )
                ]
            )
            with (
                patch("observability.config.configure_logging"),
                patch("evaluation.rag.answer_eval.create_judge_generator", return_value=stub_judge),
                patch("scripts.query.load_retrieval_models", return_value=(_StubEncoder({}), None, {})),
                patch("scripts.query.QueryRuntime", return_value=fake_runtime),
            ):
                exit_code = answer_eval_main(
                    [
                        "--merchant-id",
                        "shopviet_default",
                        "--dataset",
                        str(dataset_path),
                        "--resume",
                        "--output",
                        str(out_path),
                        "--json",
                    ]
                )

            self.assertEqual(exit_code, 0)
            fake_runtime.execute.assert_not_called()
            self.assertEqual(len(stub_judge.prompts), 1)
            self.assertIn("Cau 2?", stub_judge.prompts[0])
            final_report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(final_report["answer_metrics"]["verdict_counts"], {"PASS": 2})

    def test_judge_settings_ignores_empty_delay_env_var(self):
        with patch.dict("os.environ", {"EVAL_JUDGE_DELAY_SECONDS": ""}):
            settings = JudgeSettings(_env_file=None)
        self.assertEqual(settings.delay_seconds, 0.0)

    def test_create_judge_generator_disables_json_format_for_fpt_gpt_oss(self):
        settings = JudgeSettings(
            _env_file=None,
            provider="openai",
            model="gpt-oss-120b",
            api_key=SecretStr("fpt-test-key"),
            base_url="https://token-api.fpt.ai/v1/",
        )
        with patch("evaluation.rag.answer_eval.OpenAITextGenerator") as openai_cls:
            create_judge_generator(settings, dotenv={})
        self.assertIsNone(openai_cls.call_args.kwargs["response_format"])


if __name__ == "__main__":
    unittest.main()
