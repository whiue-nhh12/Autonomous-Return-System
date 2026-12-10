import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from pydantic import SecretStr

from rag.retrieval.config import RetrievalSettings
from rag.retrieval.factory import create_retrieval_pipeline


def _make_settings(**overrides) -> RetrievalSettings:
    return RetrievalSettings(_env_file=None, **overrides)


class TestRetrievalFactoryPerStageLLM(unittest.TestCase):
    def _build_pipeline(self, retrieval_settings: RetrievalSettings, **kwargs):
        storage_settings = SimpleNamespace(published_versions_manifest="manifest.json")
        repository = SimpleNamespace(get_published_versions=dict)
        return create_retrieval_pipeline(
            storage_settings,
            vector_backend=MagicMock(),
            repository=repository,
            keyword_backend=MagicMock(),
            query_encoder=MagicMock(),
            retrieval_settings=retrieval_settings,
            **kwargs,
        )

    def test_splits_providers_models_and_keys_per_stage(self):
        settings = _make_settings(
            enable_query_classification=True,
            enable_query_rewriting=True,
            enable_hyde=True,
            llm_provider="genai",
            llm_model="gemini-default",
            llm_api_key=SecretStr("default-key"),
            query_classifier_provider="groq",
            query_classifier_model="llama-3.1-8b-instant",
            query_classifier_api_key=SecretStr("groq-classifier-key"),
            query_rewriter_provider="genai",
            query_rewriter_model="gemini-rewrite",
            query_rewriter_api_key=SecretStr("gemini-rewrite-key"),
            hyde_provider="openai",
            hyde_model="gpt-4o-mini",
            hyde_api_key=SecretStr("openai-hyde-key"),
            hyde_base_url="https://api.example/v1",
            graph_extractor_provider="groq",
            graph_extractor_model="qwen/qwen3.8-27b",
            graph_extractor_api_key=SecretStr("groq-graph-key"),
        )

        with (
            patch("rag.retrieval.factory.GroqTextGenerator", side_effect=lambda **kw: ("groq", kw)) as groq_cls,
            patch("rag.retrieval.factory.GeminiTextGenerator", side_effect=lambda **kw: ("genai", kw)) as gemini_cls,
            patch("rag.retrieval.factory.OpenAITextGenerator", side_effect=lambda **kw: ("openai", kw)) as openai_cls,
        ):
            pipeline = self._build_pipeline(settings, graph_repository=MagicMock())

        self.assertEqual(groq_cls.call_count, 2)
        self.assertEqual(gemini_cls.call_count, 1)
        self.assertEqual(openai_cls.call_count, 1)

        self.assertEqual(
            pipeline.query_classifier.generator,
            (
                "groq",
                {
                    "model": "llama-3.1-8b-instant",
                    "api_key": "groq-classifier-key",
                    "base_url": None,
                    "timeout_seconds": 25.0,
                    "response_format": {"type": "json_object"},
                },
            ),
        )
        self.assertEqual(
            pipeline.query_rewriter.generator,
            (
                "genai",
                {
                    "model": "gemini-rewrite",
                    "api_key": "gemini-rewrite-key",
                    "base_url": None,
                    "timeout_seconds": 25.0,
                    "response_mime_type": None,
                },
            ),
        )
        self.assertEqual(
            pipeline.hyde_generator.generator,
            (
                "openai",
                {
                    "model": "gpt-4o-mini",
                    "api_key": "openai-hyde-key",
                    "base_url": "https://api.example/v1",
                    "response_format": None,
                },
            ),
        )
        self.assertEqual(
            pipeline.graph_extractor.generator,
            (
                "groq",
                {
                    "model": "qwen/qwen3.8-27b",
                    "api_key": "groq-graph-key",
                    "base_url": None,
                    "timeout_seconds": 25.0,
                    "response_format": {"type": "json_object"},
                },
            ),
        )

    def test_shares_generator_when_stages_resolve_to_same_config(self):
        settings = _make_settings(
            enable_query_classification=True,
            enable_query_rewriting=True,
            enable_hyde=True,
            llm_provider="genai",
            llm_model="gemini-3.5-flash-lite",
            llm_api_key=SecretStr("shared-key"),
        )

        with patch("rag.retrieval.factory.GeminiTextGenerator", side_effect=lambda **kw: object()) as gemini_cls:
            pipeline = self._build_pipeline(settings)

        # query_rewriter and hyde share the plain-text client; query_classifier uses JSON mode.
        self.assertEqual(gemini_cls.call_count, 2)
        self.assertIs(pipeline.query_rewriter.generator, pipeline.hyde_generator.generator)
        self.assertIsNot(pipeline.query_classifier.generator, pipeline.query_rewriter.generator)

    def test_missing_api_key_reports_stage_and_fallback_env_names(self):
        settings = _make_settings(enable_hyde=True, llm_api_key=None)
        with self.assertRaisesRegex(ValueError, "RETRIEVAL_HYDE_API_KEY or RETRIEVAL_LLM_API_KEY"):
            self._build_pipeline(settings)

    def test_injected_text_generator_used_as_fallback_when_no_stage_override(self):
        settings = _make_settings(
            enable_query_classification=True,
            enable_query_rewriting=True,
            llm_api_key=None,
            query_classifier_provider="groq",
            query_classifier_model="qwen/qwen3.8-27b",
            query_classifier_api_key=SecretStr("groq-key"),
        )
        injected = MagicMock()
        with patch("rag.retrieval.factory.GroqTextGenerator", side_effect=lambda **kw: ("groq", kw)) as groq_cls:
            pipeline = self._build_pipeline(settings, text_generator=injected)
        self.assertEqual(groq_cls.call_count, 1)
        self.assertEqual(pipeline.query_classifier.generator[0], "groq")
        self.assertIs(pipeline.query_rewriter.generator, injected)


if __name__ == "__main__":
    unittest.main()
