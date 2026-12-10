"""Environment-backed settings for optional retrieval enhancements."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

LLMProvider = Literal["openai", "genai", "groq"]
RetrievalLLMStage = Literal[
    "query_classifier",
    "query_rewriter",
    "hyde",
    "graph_extractor",
]


class RetrievalSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RETRIEVAL_",
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    enable_reranker: bool = False
    enable_query_rewriting: bool = False
    enable_query_classification: bool = False
    enable_hyde: bool = False
    bm25_remove_stop_words: bool = True
    bm25_stop_words: list[str] | None = None

    # Default LLM settings shared across retrieval stages unless overridden below.
    llm_provider: LLMProvider = "genai"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None

    # Optional per-stage LLM overrides (provider, model, api_key, base_url).
    query_classifier_provider: LLMProvider | None = None
    query_classifier_model: str | None = None
    query_classifier_api_key: SecretStr | None = None
    query_classifier_base_url: str | None = None

    query_rewriter_provider: LLMProvider | None = None
    query_rewriter_model: str | None = None
    query_rewriter_api_key: SecretStr | None = None
    query_rewriter_base_url: str | None = None

    hyde_provider: LLMProvider | None = None
    hyde_model: str | None = None
    hyde_api_key: SecretStr | None = None
    hyde_base_url: str | None = None

    graph_extractor_provider: LLMProvider | None = None
    graph_extractor_model: str | None = None
    graph_extractor_api_key: SecretStr | None = None
    graph_extractor_base_url: str | None = None

    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_batch_size: int = Field(default=16, gt=0)
    reranker_max_length: int = Field(default=512, gt=0)
    reranker_timeout_seconds: float = Field(default=4.0, gt=0)
    rerank_candidate_count: int = Field(default=40, gt=0)
    max_chunks_per_doc: int | None = Field(default=None, ge=1)
    enable_graph_chunk_fusion: bool = True
    graph_rrf_weight: float = Field(default=0.75, ge=0.0)
    graph_min_score: float = Field(default=0.0, ge=0.0)
    enable_neighbor_expansion: bool = True
    max_rewrites: int = Field(default=2, ge=0, le=2)
    generation_max_tokens: int = Field(default=1024, gt=0)
    generation_timeout_seconds: float = Field(default=25.0, gt=0)
    augmentation_cache_ttl_seconds: float = Field(default=900.0, gt=0)
    augmentation_cache_size: int = Field(default=1000, gt=0)

    def has_stage_override(self, stage: RetrievalLLMStage) -> bool:
        return any(
            getattr(self, f"{stage}_{field}") is not None
            for field in ("provider", "model", "api_key", "base_url")
        )

    def resolve_llm_config(self, stage: RetrievalLLMStage) -> tuple[LLMProvider, str, str, str | None]:
        provider: LLMProvider = getattr(self, f"{stage}_provider") or self.llm_provider
        model: str = getattr(self, f"{stage}_model") or self.llm_model
        secret: SecretStr | None = getattr(self, f"{stage}_api_key") or self.llm_api_key
        api_key = secret.get_secret_value().strip() if secret else ""
        base_url: str | None = getattr(self, f"{stage}_base_url") or self.llm_base_url or None
        return provider, model, api_key, base_url


@lru_cache(maxsize=1)
def get_retrieval_settings() -> RetrievalSettings:
    return RetrievalSettings()
