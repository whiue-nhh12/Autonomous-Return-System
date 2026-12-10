"""Run end-to-end retrieval and answer generation for one query.

Examples:
    python -m scripts.query --merchant-id shop-123 "Điều kiện hoàn tiền khi sản phẩm bị lỗi là gì?"
    python -m scripts.query --merchant-id shop-123 --limit 8 --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Self

from dotenv import dotenv_values

from observability.config import configure_logging
from rag.core.config import get_settings
from rag.core.llm.text_generation import (
    GeminiTextGenerator,
    GroqTextGenerator,
    OpenAITextGenerator,
    TextGenerator,
)
from rag.core.schemas.retrieval_schemas import Query, RetrieveResult
from rag.document_store.document.repository import PostgresDocumentRepository
from rag.embedding.embedding import Sentence_transformer
from rag.graph.neo4j_repository import Neo4jGraphRepository
from rag.retrieval.config import RetrievalSettings, get_retrieval_settings
from rag.retrieval.factory import create_retrieval_pipeline
from rag.retrieval.query_encoder import QueryEncoder, SentenceTransformerQueryEncoder
from rag.retrieval.reranker import CrossEncoderReranker, Reranker
from rag.search.factory import create_elasticsearch_keyword_index
from rag.search.vietnamese_tokenizer import VietnameseTokenizer
from rag.vector_db.qdrant_db import QdrantDB

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _create_text_generator(
    app_settings,
    retrieval_settings: RetrievalSettings,
    dotenv: dict[str, Any],
) -> TextGenerator:
    """Create the generator used by query routing, graph extraction, and answers."""
    provider = retrieval_settings.llm_provider
    configured_key = retrieval_settings.llm_api_key
    fallback_by_provider = {
        "openai": (
            app_settings.vlm_settings.openai.api_key or dotenv.get("OPENAI_API_KEY"),
            "OPENAI_API_KEY",
        ),
        "groq": (
            app_settings.groq_api_key.get_secret_value() or dotenv.get("GROQ_API_KEY"),
            "GROQ_API_KEY",
        ),
        "genai": (
            app_settings.vlm_settings.genai.api_key or dotenv.get("GEMINI_API_KEY"),
            "GEMINI_API_KEY",
        ),
    }
    fallback_key, env_name = fallback_by_provider[provider]
    api_key = (
        configured_key.get_secret_value().strip()
        if configured_key and configured_key.get_secret_value().strip()
        else str(fallback_key or "").strip()
    )
    if not api_key:
        raise ValueError(f"Set RETRIEVAL_LLM_API_KEY or {env_name} in .env to generate an answer")
    if provider == "openai":
        return OpenAITextGenerator(
            model=retrieval_settings.llm_model,
            api_key=api_key,
            base_url=retrieval_settings.llm_base_url or None,
        )
    if provider == "groq":
        return GroqTextGenerator(
            model=retrieval_settings.llm_model,
            api_key=api_key,
            base_url=retrieval_settings.llm_base_url or None,
            timeout_seconds=retrieval_settings.generation_timeout_seconds,
        )
    return GeminiTextGenerator(
        model=retrieval_settings.llm_model,
        api_key=api_key,
        base_url=retrieval_settings.llm_base_url or None,
        timeout_seconds=retrieval_settings.generation_timeout_seconds,
    )


def _format_rag_header(
    index: int,
    *,
    doc_id: str,
    version: int,
    chunk_id: str,
    metadata: dict[str, Any],
    doc_sources: dict[str, str] | None,
) -> tuple[str, dict[str, Any]]:
    source_file = str(
        metadata.get("source_name")
        or (doc_sources or {}).get(doc_id)
        or ""
    ).strip()
    provenance: dict[str, Any] = {}
    parts: list[str] = []
    if source_file:
        provenance["source_name"] = source_file
        parts.append(f"source_file={source_file}")
    for key in ("policy_code", "doc_title", "version_label", "effective_status"):
        val = str(metadata.get(key) or "").strip()
        if val:
            provenance[key] = val
            parts.append(f"{key}={val}")
    parts.extend([f"doc_id={doc_id}", f"version={version}", f"chunk_id={chunk_id}"])
    return f"[RAG-{index}] " + ", ".join(parts), provenance


def _retrieval_context(
    result: RetrieveResult,
    *,
    doc_sources: dict[str, str] | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    context_parts: list[str] = []
    rag_sources: list[dict[str, Any]] = []
    graph_sources: list[dict[str, Any]] = []
    chunk_to_file: dict[str, str] = {}

    for index, retrieved in enumerate(result.rag_doc, start=1):
        hit = retrieved.hit
        metadata = hit.metadata if isinstance(hit.metadata, dict) else {}
        header, provenance = _format_rag_header(
            index,
            doc_id=hit.doc_id,
            version=hit.version,
            chunk_id=hit.chunk_id,
            metadata=metadata,
            doc_sources=doc_sources,
        )
        if provenance.get("source_name"):
            chunk_to_file[hit.chunk_id] = provenance["source_name"]
        source = {
            "source": f"RAG-{index}",
            "doc_id": hit.doc_id,
            "version": hit.version,
            "chunk_id": hit.chunk_id,
            "chunk_index": hit.chunk_index,
            "score": retrieved.score,
            "rerank_score": retrieved.rerank_score,
            **provenance,
            "text": hit.text,
        }
        rag_sources.append(source)
        context_parts.append(f"{header}\n{hit.text}")

    for index, retrieved in enumerate(result.graph_doc, start=1):
        source = retrieved.model_dump(mode="json")
        source["source"] = f"GRAPH-{index}"
        rule = source.get("rule") or {}
        resolved_files: list[str] = []
        rule_source_name = str(rule.get("source_name") or "").strip()
        if rule_source_name:
            resolved_files.append(rule_source_name)
        rule_doc_id = str(rule.get("doc_id") or "").strip()
        if rule_doc_id and doc_sources and rule_doc_id in doc_sources:
            mapped = doc_sources[rule_doc_id]
            if mapped not in resolved_files:
                resolved_files.append(mapped)
        evidence = source.get("evidence") or {}
        for cid in [
            *(rule.get("source_chunks") or ()),
            *(evidence.get("source_chunks") or ()),
        ]:
            mapped = chunk_to_file.get(str(cid))
            if mapped and mapped not in resolved_files:
                resolved_files.append(mapped)
        if resolved_files:
            source["source_files"] = resolved_files
        graph_sources.append(source)
        header_meta = ", ".join(
            f"{k}={v}"
            for k, v in (
                ("source_files", ", ".join(resolved_files) if resolved_files else None),
                ("policy_code", rule.get("policy_code")),
                ("version_label", rule.get("version_label")),
            )
            if v
        )
        prefix = f"[GRAPH-{index}]" + (f" ({header_meta})" if header_meta else "")
        context_parts.append(
            f"{prefix} Policy rule and supporting evidence:\n"
            f"{json.dumps(source, ensure_ascii=False, indent=2)}"
        )

    # Keep prompts bounded if a user asks for a large number of documents.
    context = "\n\n".join(context_parts)[:30_000]
    return context, rag_sources, graph_sources


def _generate_answer(generator: TextGenerator, query: str, context: str, settings: RetrievalSettings) -> str:
    prompt = (
        "Bạn là trợ lý chính sách đổi trả và hoàn tiền. "
        "Trả lời bằng tiếng Việt, ngắn gọn, súc tích, đi thẳng vào đúng các vế được hỏi trong QUERY "
        "và CHỈ sử dụng thông tin từ CONTEXT.\n\n"
        "QUY TẮC:\n"
        "1. Trúng trọng tâm nhưng đủ ý trong vế được hỏi: Đọc hết tất cả các đoạn từ [RAG-1] đến [RAG-N] trước khi trả lời "
        "hoặc kết luận thiếu thông tin. Chỉ trả lời những nội dung QUERY yêu cầu; không tự liệt kê thêm các mục không được hỏi "
        "và không viết dòng 'Không có thông tin' cho các khía cạnh ngoài câu hỏi. "
        "Tuy nhiên, với các khía cạnh QUERY có hỏi (cách tính hoàn tiền, quy trình, kết quả xử lý, bằng chứng hoặc mức hạn chế/xử phạt), "
        "phải nêu ĐẦY ĐỦ các ý áp dụng trực tiếp trong CONTEXT: tỷ lệ/cách tính hoàn, hình thức/kênh thực hiện hoặc gửi chứng cứ, "
        "thời hạn/thời gian xử lý (ví dụ số ngày làm việc), cách duyệt (tự động/thủ công), các nhánh điều kiện đi kèm "
        "(ví dụ cả mốc >= 48 giờ lẫn < 48 giờ nếu cùng nằm trong khung xử lý), và các hệ quả hoặc mức leo thang "
        "(từ chối yêu cầu, ghi nhận vi phạm, mức cảnh báo cấp mấy, khóa vĩnh viễn nếu có). "
        "Bỏ qua mọi đoạn CONTEXT thuộc ngành hàng hoặc chính sách khác với QUERY.\n"
        "2. Không bịa, không trộn dòng bảng và bắt buộc tính số tiền cụ thể: Giữ nguyên mọi con số, tỷ lệ, thời hạn, chi phí đúng theo CONTEXT; "
        "chỉ báo thiếu đối với phần thật sự được QUERY hỏi nhưng không có dữ liệu trong CONTEXT. "
        "Nếu QUERY cho sẵn giá trị đơn hàng/số tiền cụ thể và hỏi sẽ nhận lại bao nhiêu tiền hoặc mất phí bao nhiêu, "
        "BẮT BUỘC tự nhân/trừ và ghi rõ số tiền VND cụ thể bên cạnh tỷ lệ phần trăm/phí (ví dụ đơn 10.000.000 VND hoàn 80%-90% thì ghi rõ 8.000.000 - 9.000.000 VND). "
        "Kiểm tra kỹ phép so sánh số và đúng khoảng trong bảng trước khi kết luận "
        "(ví dụ: 2.500.000 > 2.000.000; 20 ngày < 30 ngày nên KHÔNG đạt; 30 giờ nằm trong khoảng 24-72 giờ chứ không phải < 24 giờ). "
        "Tuyệt đối KHÔNG lấy mức hoàn/thời hạn/cách duyệt của dòng hoặc ngưỡng này (ví dụ <= 20.000.000 VND hoàn 100%) gán sang ngưỡng khác "
        "(ví dụ > 20.000.000 VND ghi 'Theo kết quả'), và KHÔNG viết kết luận mâu thuẫn với điều kiện vừa phân tích.\n"
        "3. Phân biệt ngoại lệ duyệt thủ công vs ngoại lệ từ chối: "
        "Với ngoại lệ chống lạm dụng hoặc kiểm soát thủ công gắn trên một tình huống đã có mức bồi hoàn riêng trong cùng quy tắc "
        "(ví dụ giao trễ > 45 phút được hoàn phí ship + voucher 20.000 VND nhưng tỷ lệ khiếu nại > 30% thì chuyển duyệt thủ công), "
        "giữ nguyên quyền lợi gốc đó và nêu rõ cách duyệt thủ công; chỉ áp dụng khi dòng/nhánh quy tắc đó không quy định mức hoàn riêng khác. "
        "Chỉ các ngoại lệ từ chối/hoàn 0% (quá hạn, no-show, hết hạn, hàng không đổi trả...) mới ghi đè mức hoàn thành 0%.\n"
        "4. Khớp đúng chính sách & phiên bản qua metadata: Đối chiếu kỹ source_file, policy_code, doc_title, version_label "
        "và effective_status trên cả [RAG-i] lẫn [GRAPH-i]. "
        "Nếu QUERY KHÔNG hỏi về phiên bản cũ (v1, trước đây, hết hiệu lực, hay so sánh v1 và v2), hãy BỎ QUA các đoạn có effective_status "
        "là 'Hết hiệu lực' khi đã có chính sách 'Đang áp dụng'. Chỉ đối chiếu và nêu cả v1 lẫn v2 (ghi rõ từng phiên bản) khi QUERY "
        "trực tiếp hỏi về v1 hoặc yêu cầu so sánh giữa các phiên bản. "
        "Không trộn quy tắc của CS-27 v2 (28_shopviet_hang_hoa_v2.pdf) sang CS-01 (01_thuong_mai_dien_tu_hang_hoa.pdf) khi QUERY nêu đúng "
        "chính sách hoặc phạm vi (ví dụ 'nhóm hàng hoá thương mại điện tử' là CS-01); nếu QUERY không nêu chính sách cụ thể mà hai chính sách "
        "đang áp dụng khác nhau về mốc áp dụng, nêu ngắn gọn cả hai theo từng mã chính sách.\n"
        "5. Trích dẫn nguồn rời: Kết hợp cả [RAG-i] và [GRAPH-i] nếu phù hợp, gắn mã rời [RAG-1], [RAG-2], [GRAPH-1] "
        "(không viết gộp dải như [RAG-1 đến RAG-8]).\n\n"
        f"QUERY:\n{query}\n\nCONTEXT:\n{context or '(Không tìm thấy tài liệu liên quan.)'}"
    )
    return generator.generate(
        prompt,
        max_tokens=settings.generation_max_tokens,
        timeout_seconds=settings.generation_timeout_seconds,
    )


def load_retrieval_models(
    retrieval_settings: RetrievalSettings,
) -> tuple[SentenceTransformerQueryEncoder, CrossEncoderReranker | None, dict[str, float]]:
    """Eagerly load embedding and optional reranker models to avoid cold-start timeouts."""
    model_timings: dict[str, float] = {}
    started = perf_counter()
    model = Sentence_transformer().load_model()
    model_timings["load_embedding_model"] = round((perf_counter() - started) * 1000, 2)
    query_encoder = SentenceTransformerQueryEncoder(model=model)

    reranker = None
    if retrieval_settings.enable_reranker:
        rerank_started = perf_counter()
        reranker = CrossEncoderReranker(
            model_name=retrieval_settings.reranker_model,
            batch_size=retrieval_settings.reranker_batch_size,
            max_length=retrieval_settings.reranker_max_length,
        )
        reranker._load()
        model_timings["load_reranker"] = round((perf_counter() - rerank_started) * 1000, 2)
    return query_encoder, reranker, model_timings


class QueryRuntime:
    """Reusable RAG query runtime separating one-time client setup from per-query execution."""

    def __init__(
        self,
        *,
        query_encoder: QueryEncoder | None = None,
        reranker: Reranker | None = None,
        enable_llm: bool = True,
        enable_graph: bool = True,
        retrieval_settings: RetrievalSettings | None = None,
    ) -> None:
        self._provided_query_encoder = query_encoder
        self._provided_reranker = reranker
        self._enable_llm = enable_llm
        self._enable_graph = enable_graph
        self._provided_retrieval_settings = retrieval_settings
        self.app_settings: Any = None
        self.retrieval_settings: RetrievalSettings | None = None
        self.generator: TextGenerator | None = None
        self.repository: PostgresDocumentRepository | None = None
        self.vector_backend: QdrantDB | None = None
        self.graph_repository: Neo4jGraphRepository | None = None
        self.keyword_backend: Any = None
        self.pipeline: Any = None
        self.startup_timings_ms: dict[str, float] = {}

    def __enter__(self) -> Self:
        self.initialize()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def initialize(self) -> dict[str, float]:
        stage = "load application settings"
        startup_ms: dict[str, float] = {}
        init_started = perf_counter()
        try:
            step_started = perf_counter()
            self.app_settings = get_settings()
            self.retrieval_settings = self._provided_retrieval_settings or get_retrieval_settings()
            dotenv = dotenv_values(_PROJECT_ROOT / ".env")
            alias_path = _PROJECT_ROOT / "rag" / "data" / "policy_aliases.json"
            with alias_path.open("r", encoding="utf-8") as alias_file:
                aliases = json.load(alias_file)
            if not isinstance(aliases, dict):
                raise TypeError(f"Alias file must contain a JSON object: {alias_path}")
            startup_ms["settings_and_aliases"] = round((perf_counter() - step_started) * 1000, 2)

            enabled_stages = [
                stage_name
                for stage_name, is_enabled in (
                    ("query_classifier", self.retrieval_settings.enable_query_classification),
                    ("query_rewriter", self.retrieval_settings.enable_query_rewriting),
                    ("hyde", self.retrieval_settings.enable_hyde),
                    ("graph_extractor", self._enable_graph),
                )
                if is_enabled
            ]
            needs_default_llm = self._enable_llm or any(
                not self.retrieval_settings.resolve_llm_config(name)[2]
                for name in enabled_stages
            )
            if needs_default_llm:
                stage = f"initialize {self.retrieval_settings.llm_provider} LLM"
                step_started = perf_counter()
                self.generator = _create_text_generator(self.app_settings, self.retrieval_settings, dotenv)
                startup_ms["init_llm"] = round((perf_counter() - step_started) * 1000, 2)

            stage = "initialize PostgreSQL repository"
            step_started = perf_counter()
            self.repository = PostgresDocumentRepository(
                self.app_settings.storage_settings.postgres_url_value
            )
            startup_ms["connect_postgres"] = round((perf_counter() - step_started) * 1000, 2)

            qdrant_url = os.getenv("QDRANT_URL") or str(dotenv.get("QDRANT_URL") or "http://localhost:6333")
            qdrant_collection = str(dotenv.get("QDRANT_COLLECTION") or QdrantDB.DEFAULT_COLLECTION)
            stage = f"initialize Qdrant client at {qdrant_url}, collection={qdrant_collection}"
            step_started = perf_counter()
            self.vector_backend = QdrantDB(
                url=qdrant_url,
                collection_name=qdrant_collection,
            )
            startup_ms["connect_qdrant"] = round((perf_counter() - step_started) * 1000, 2)

            if self._enable_graph:
                graph_settings = self.app_settings.graph_settings
                stage = f"initialize Neo4j driver at {graph_settings.neo4j_uri}"
                step_started = perf_counter()
                self.graph_repository = Neo4jGraphRepository(
                    uri=graph_settings.neo4j_uri,
                    username=graph_settings.neo4j_username,
                    password=graph_settings.neo4j_password.get_secret_value(),
                )
                startup_ms["connect_neo4j"] = round((perf_counter() - step_started) * 1000, 2)

            tokenizer = VietnameseTokenizer(
                stop_words=self.retrieval_settings.bm25_stop_words,
                remove_stop_words=self.retrieval_settings.bm25_remove_stop_words,
            )
            stage = (
                "connect to Elasticsearch at "
                f"{self.app_settings.storage_settings.elasticsearch_url}, "
                f"index={self.app_settings.storage_settings.elasticsearch_index}"
            )
            step_started = perf_counter()
            self.keyword_backend = create_elasticsearch_keyword_index(
                self.app_settings.storage_settings,
                tokenizer=tokenizer,
            )
            startup_ms["connect_elasticsearch"] = round((perf_counter() - step_started) * 1000, 2)

            stage = "build retrieval pipeline"
            step_started = perf_counter()
            self.pipeline = create_retrieval_pipeline(
                self.app_settings.storage_settings,
                vector_backend=self.vector_backend,
                repository=self.repository,
                keyword_backend=self.keyword_backend,
                graph_repository=self.graph_repository,
                tokenizer=tokenizer,
                retrieval_settings=self.retrieval_settings,
                text_generator=self.generator,
                query_encoder=self._provided_query_encoder,
                reranker=self._provided_reranker,
                aliases=aliases,
            )
            startup_ms["build_pipeline"] = round((perf_counter() - step_started) * 1000, 2)
            startup_ms["clients_total"] = round((perf_counter() - init_started) * 1000, 2)
            self.startup_timings_ms = startup_ms
            return dict(startup_ms)
        except Exception as exc:
            self.close()
            raise RuntimeError(f"{stage} failed ({type(exc).__name__}): {exc}") from exc

    def execute(
        self,
        query_text: str,
        *,
        merchant_id: str,
        limit: int = 5,
        skip_generation: bool = False,
    ) -> dict[str, Any]:
        if not query_text.strip():
            raise ValueError("Query must not be empty")
        if limit <= 0:
            raise ValueError("limit must be greater than zero")
        if self.pipeline is None or self.retrieval_settings is None:
            raise RuntimeError("QueryRuntime must be initialized before calling execute()")

        stage = "classify query and tokenize it for BM25"
        timings_ms: dict[str, float] = {}
        request_started = perf_counter()
        try:
            normalized_query = query_text.strip()
            query = Query(query=normalized_query)
            self.pipeline.timings.reset()
            stage_start = perf_counter()
            with self.pipeline.timings.measure("query.prepare"):
                prepared_query = self.pipeline.prepare_query(query)
            timings_ms["query_preparation"] = round((perf_counter() - stage_start) * 1000, 2)

            stage = "retrieve from Elasticsearch/Qdrant and, when routed, Neo4j"
            stage_start = perf_counter()
            result = self.pipeline.retrieve(
                prepared_query,
                merchant_id=merchant_id,
                limit=limit,
                reset_timings=False,
            )
            timings_ms["retrieval"] = round((perf_counter() - stage_start) * 1000, 2)
            retrieval_timings_ms = self.pipeline.timings.snapshot_ms()

            stage = "build retrieval context"
            stage_start = perf_counter()
            doc_sources = self.get_doc_source_names(merchant_id)
            context, rag_sources, graph_sources = _retrieval_context(
                result,
                doc_sources=doc_sources,
            )
            timings_ms["context_building"] = round((perf_counter() - stage_start) * 1000, 2)

            if skip_generation:
                answer = ""
                timings_ms["answer_generation"] = 0.0
            else:
                if self.generator is None:
                    raise RuntimeError("Text generator is not initialized")
                stage = (
                    f"generate response with {self.retrieval_settings.llm_provider} "
                    f"model {self.retrieval_settings.llm_model}"
                )
                stage_start = perf_counter()
                answer = _generate_answer(
                    self.generator,
                    normalized_query,
                    context,
                    self.retrieval_settings,
                )
                timings_ms["answer_generation"] = round((perf_counter() - stage_start) * 1000, 2)

            timings_ms["total"] = round((perf_counter() - request_started) * 1000, 2)
            return {
                "input": {
                    "query": normalized_query,
                    "status_worthy": prepared_query.status_worthy,
                    "bm25_tokens": prepared_query.bm25_tokens,
                    "graph_query": (
                        prepared_query.graph_query.model_dump(mode="json")
                        if prepared_query.graph_query is not None
                        else None
                    ),
                },
                "output": {
                    "response": answer,
                    "score": result.score,
                    "rag_documents": rag_sources,
                    "graph_documents": graph_sources,
                },
                "timings_ms": timings_ms,
                "retrieval_timings_ms": retrieval_timings_ms,
            }
        except Exception as exc:
            raise RuntimeError(f"{stage} failed ({type(exc).__name__}): {exc}") from exc

    def get_doc_source_names(self, merchant_id: str) -> dict[str, str]:
        """Return published doc_id -> source_name mapping for a merchant."""
        if self.repository is None:
            return {}
        try:
            return self.repository.get_published_sources(merchant_id)
        except Exception:  # noqa: BLE001
            return {}

    def config_snapshot(
        self,
        *,
        merchant_id: str,
        limit: int,
        skip_generation: bool = False,
    ) -> dict[str, Any]:
        settings = self.retrieval_settings or get_retrieval_settings()
        return {
            "merchant_id": merchant_id,
            "limit": limit,
            "embedding_model": Sentence_transformer.DEFAULT_MODEL,
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "query_classification": settings.enable_query_classification,
            "query_rewriting": settings.enable_query_rewriting,
            "hyde": settings.enable_hyde,
            "reranker": settings.enable_reranker,
            "rerank_candidate_count": settings.rerank_candidate_count,
            "max_chunks_per_doc": settings.max_chunks_per_doc,
            "graph_rag": self.graph_repository is not None,
            "graph_chunk_fusion": (
                self.graph_repository is not None and settings.enable_graph_chunk_fusion
            ),
            "graph_rrf_weight": settings.graph_rrf_weight,
            "answer_generation": not skip_generation,
        }

    def close(self) -> None:
        if self.pipeline is not None:
            self.pipeline.close()
        elif self.keyword_backend is not None:
            self.keyword_backend.close()
        if self.vector_backend is not None:
            self.vector_backend.close()
        if self.graph_repository is not None:
            self.graph_repository.close()
        if self.repository is not None:
            self.repository.engine.dispose()
        self.pipeline = None
        self.keyword_backend = None
        self.vector_backend = None
        self.graph_repository = None
        self.repository = None


def apply_reranker_override(
    settings: RetrievalSettings,
    reranker_flag: str | None,
) -> RetrievalSettings:
    """Return settings with an explicit CLI --reranker on/off override applied."""
    if reranker_flag is None:
        return settings
    return settings.model_copy(update={"enable_reranker": reranker_flag == "on"})


def run_query(
    query_text: str,
    *,
    merchant_id: str,
    limit: int = 5,
    query_encoder: QueryEncoder | None = None,
    reranker: Reranker | None = None,
    retrieval_settings: RetrievalSettings | None = None,
    skip_generation: bool = False,
) -> tuple[dict[str, Any], float]:
    if not query_text.strip():
        raise ValueError("Query must not be empty")
    if limit <= 0:
        raise ValueError("limit must be greater than zero")

    total_start = perf_counter()
    with QueryRuntime(
        query_encoder=query_encoder,
        reranker=reranker,
        retrieval_settings=retrieval_settings,
    ) as runtime:
        payload = runtime.execute(
            query_text,
            merchant_id=merchant_id,
            limit=limit,
            skip_generation=skip_generation,
        )
        init_ms = runtime.startup_timings_ms.get("clients_total", 0.0)
        timings_ms = {
            "initialization": init_ms,
            **payload["timings_ms"],
            "total": round((perf_counter() - total_start) * 1000, 2),
        }
        payload["timings_ms"] = timings_ms
        return payload, timings_ms["total"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Retrieve policy documents and generate an answer.")
    parser.add_argument("--merchant-id", required=True, help="Trusted merchant scope for this query")
    parser.add_argument("query", nargs="?", help="Question to send to the retrieval system")
    parser.add_argument("--limit", type=int, default=5, help="Maximum number of results per retrieval source")
    parser.add_argument(
        "--reranker",
        choices=("on", "off"),
        default=None,
        help="Enable or disable cross-encoder reranking (overrides RETRIEVAL_ENABLE_RERANKER)",
    )
    parser.add_argument("--json", action="store_true", help="Print the complete input/output as JSON")
    return parser


def main() -> int:
    configure_logging()
    args = build_parser().parse_args()
    query = "Tôi mua một chiếc áo sơ mi giảm giá 50% nhưng bị rộng. Tôi có được hoàn tiền không và phí vận chuyển gửi trả tính thế nào?"
    query_text = args.query if args.query is not None else query
    try:
        retrieval_settings = (
            apply_reranker_override(get_retrieval_settings(), args.reranker)
            if args.reranker is not None
            else None
        )
        result, _ = run_query(
            query_text,
            merchant_id=args.merchant_id,
            limit=args.limit,
            retrieval_settings=retrieval_settings,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Query failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    print("=== INPUT ===")
    print(f"Query: {result['input']['query']}")
    print(f"Routing: {', '.join(result['input']['status_worthy']) or 'Normal'}")
    print(f"BM25 tokens: {' '.join(result['input']['bm25_tokens']) or '(none)'}")
    print("\n=== RESPONSE ===")
    print(result["output"]["response"])
    print(f"\nRetrieval score: {result['output']['score']:.4f}")
    timing_labels = {
        "initialization": "Khởi tạo",
        "query_preparation": "Chuẩn bị query",
        "retrieval": "Truy xuất dữ liệu",
        "context_building": "Dựng context",
        "answer_generation": "Sinh câu trả lời",
        "total": "Tổng thời gian query",
    }
    print("\n=== THỜI GIAN CÁC CÔNG ĐOẠN ===")
    for stage, label in timing_labels.items():
        print(f"{label:<24} {result['timings_ms'][stage]:>10.2f} ms")
    print("Sources:")
    for source in result["output"]["rag_documents"]:
        print(f"- [{source['source']}] {source['doc_id']} / {source['chunk_id']} (score={source['score']:.4f})")
        print(f"  Text: {source['text'] or '(không có nội dung)'}")
    for source in result["output"]["graph_documents"]:
        print("Graph document:  \n")
        rule = source.get("rule") or {}
        print(f"- [{source['source']}] rule={rule.get('id', 'unknown')} (score={source.get('score', 0):.4f})")
        print(f"  Policy: {json.dumps(rule, ensure_ascii=False)}")
        evidence = source.get("evidence") or {}
        evidence_texts = evidence.get("evidence_text") or []
        if evidence_texts:
            for evidence_text in evidence_texts:
                print(f"  Evidence: {evidence_text}")
        else:
            print("  Evidence: (không có đoạn trích)")
    if not result["output"]["rag_documents"] and not result["output"]["graph_documents"]:
        print("- Không tìm thấy nguồn phù hợp")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
