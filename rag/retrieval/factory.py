"""Factories for configured retrieval strategies."""

from rag.core.config import StorageSettings
from rag.core.llm.text_generation import (
    GeminiTextGenerator,
    GroqTextGenerator,
    OpenAITextGenerator,
    TextGenerator,
)
from rag.document_store.document.repository import PostgresDocumentRepository
from rag.graph.extractor import GraphExtractor
from rag.retrieval.config import (
    RetrievalLLMStage,
    RetrievalSettings,
    get_retrieval_settings,
)
from rag.retrieval.hybrid_search import HybridSearch, VectorSearchBackend
from rag.retrieval.hyde import HyDEGenerator, LLMHyDEGenerator
from rag.retrieval.pipeline import RetrievalPipeline
from rag.retrieval.query_classifier import QueryClassifier
from rag.retrieval.query_encoder import QueryEncoder, SentenceTransformerQueryEncoder
from rag.retrieval.query_rewriter import LLMQueryRewriter, QueryRewriter
from rag.retrieval.reranker import CrossEncoderReranker, Reranker
from rag.search.base_keyword_search import BaseKeywordSearch
from rag.search.factory import create_elasticsearch_keyword_index
from rag.search.vietnamese_tokenizer import VietnameseTokenizer


def create_retrieval_pipeline(
    settings: StorageSettings,
    *,
    vector_backend: VectorSearchBackend,
    repository: PostgresDocumentRepository,
    keyword_backend: BaseKeywordSearch | None = None,
    client=None,
    tokenizer: VietnameseTokenizer | None = None,
    retrieval_settings: RetrievalSettings | None = None,
    text_generator: TextGenerator | None = None,
    query_encoder: QueryEncoder | None = None,
    query_rewriter: QueryRewriter | None = None,
    hyde_generator: HyDEGenerator | None = None,
    reranker: Reranker | None = None,
    graph_repository=None,
    graph_extractor: GraphExtractor | None = None,
    aliases: dict | None = None,
) -> RetrievalPipeline:
    retrieval_settings = retrieval_settings or get_retrieval_settings()
    tokenizer = tokenizer or VietnameseTokenizer(
        stop_words=retrieval_settings.bm25_stop_words,
        remove_stop_words=retrieval_settings.bm25_remove_stop_words,
    )
    if keyword_backend is None:
        keyword_backend = create_elasticsearch_keyword_index(
            settings,
            client=client,
            tokenizer=tokenizer,
        )

    stage_generators: dict[tuple[str, str, str, str | None, bool], TextGenerator] = {}

    def _get_stage_generator(stage: RetrievalLLMStage, *, json_mode: bool = False) -> TextGenerator:
        if text_generator is not None and not retrieval_settings.has_stage_override(stage):
            return text_generator
        resolved = (*retrieval_settings.resolve_llm_config(stage), json_mode)
        generator = stage_generators.get(resolved)
        if generator is None:
            generator = _create_text_generator(
                retrieval_settings,
                stage=stage,
                timeout_seconds=retrieval_settings.generation_timeout_seconds,
                json_mode=json_mode,
            )
            stage_generators[resolved] = generator
        return generator

    cache_options = {
        "cache_ttl_seconds": retrieval_settings.augmentation_cache_ttl_seconds,
        "cache_size": retrieval_settings.augmentation_cache_size,
    }
    if retrieval_settings.enable_query_rewriting and query_rewriter is None:
        query_rewriter = LLMQueryRewriter(
            _get_stage_generator("query_rewriter"),
            max_tokens=retrieval_settings.generation_max_tokens,
            timeout_seconds=retrieval_settings.generation_timeout_seconds,
            **cache_options,
        )
    query_classifier = None
    if retrieval_settings.enable_query_classification:
        query_classifier = QueryClassifier(
            _get_stage_generator("query_classifier", json_mode=True),
            max_tokens=retrieval_settings.generation_max_tokens,
            timeout_seconds=retrieval_settings.generation_timeout_seconds,
        )
    if graph_repository is not None and graph_extractor is None:
        graph_extractor = GraphExtractor(
            generator=_get_stage_generator("graph_extractor", json_mode=True),
            max_tokens=max(retrieval_settings.generation_max_tokens, 1024),
            timeout_seconds=retrieval_settings.generation_timeout_seconds,
            aliases=aliases,
        )
    if retrieval_settings.enable_hyde and hyde_generator is None:
        hyde_generator = LLMHyDEGenerator(
            _get_stage_generator("hyde"),
            max_tokens=retrieval_settings.generation_max_tokens,
            timeout_seconds=retrieval_settings.generation_timeout_seconds,
            **cache_options,
        )

    if query_encoder is None:
        query_encoder = SentenceTransformerQueryEncoder()
    if retrieval_settings.enable_reranker and reranker is None:
        reranker = CrossEncoderReranker(
            model_name=retrieval_settings.reranker_model,
            batch_size=retrieval_settings.reranker_batch_size,
            max_length=retrieval_settings.reranker_max_length,
        )

    hybrid_search = HybridSearch(
        vector_backend=vector_backend,
        keyword_backend=keyword_backend,
    )
    return RetrievalPipeline(
        hybrid_search=hybrid_search,
        vector_backend=vector_backend,
        query_encoder=query_encoder,
        manifest_path=settings.published_versions_manifest,
        published_versions_loader=repository.get_published_versions,
        query_rewriter=query_rewriter,
        hyde_generator=hyde_generator,
        reranker=reranker,
        query_classifier=query_classifier,
        graph_repository=graph_repository,
        graph_extractor=graph_extractor,
        enable_query_rewriting=retrieval_settings.enable_query_rewriting,
        enable_hyde=retrieval_settings.enable_hyde,
        enable_reranker=retrieval_settings.enable_reranker,
        max_rewrites=retrieval_settings.max_rewrites,
        rerank_candidate_count=retrieval_settings.rerank_candidate_count,
        reranker_timeout_seconds=retrieval_settings.reranker_timeout_seconds,
        max_chunks_per_doc=retrieval_settings.max_chunks_per_doc,
        enable_graph_chunk_fusion=retrieval_settings.enable_graph_chunk_fusion,
        graph_rrf_weight=retrieval_settings.graph_rrf_weight,
        graph_min_score=retrieval_settings.graph_min_score,
        enable_neighbor_expansion=retrieval_settings.enable_neighbor_expansion,
    )


def _create_text_generator(
    settings: RetrievalSettings,
    *,
    stage: RetrievalLLMStage,
    timeout_seconds: float,
    json_mode: bool = False,
) -> TextGenerator:
    provider, model, api_key, base_url = settings.resolve_llm_config(stage)
    if not api_key:
        stage_env = f"RETRIEVAL_{stage.upper()}_API_KEY"
        raise ValueError(
            f"Retrieval stage '{stage}' requires {stage_env} or RETRIEVAL_LLM_API_KEY"
        )
    response_format = {"type": "json_object"} if json_mode else None
    if provider == "openai":
        return OpenAITextGenerator(
            model=model,
            api_key=api_key,
            base_url=base_url,
            response_format=response_format,
        )
    if provider == "groq":
        return GroqTextGenerator(
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            response_format=response_format,
        )
    return GeminiTextGenerator(
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        response_mime_type="application/json" if json_mode else None,
    )
