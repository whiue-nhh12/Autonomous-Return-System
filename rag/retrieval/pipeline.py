"""Orchestrate query preparation, retrieval, fusion, and reranking."""

from __future__ import annotations

import inspect
import json
import logging
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter

from observability.events import log_event
from rag.core.schemas.retrieval_schemas import Query, RetrieveResult
from rag.core.schemas.search_schemas import SearchHit
from rag.graph.extractor import GraphExtractor
from rag.retrieval.hybrid_search import (
    HybridSearch,
    HybridSearchResult,
    VectorSearchBackend,
)
from rag.retrieval.hyde import HyDEGenerator
from rag.retrieval.query_classifier import QueryClassifier
from rag.retrieval.query_encoder import QueryEncoder
from rag.retrieval.query_rewriter import LLMQueryRewriter, QueryRewriter
from rag.retrieval.reranker import Reranker

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalResult:
    hit: SearchHit
    score: float
    keyword_score: float | None
    vector_score: float | None
    rerank_score: float | None = None

    @property
    def rrf_score(self) -> float:
        return self.score


class RetrievalPipeline:
    """Prepare query variants and orchestrate hybrid retrieval components."""

    def __init__(
        self,
        *,
        hybrid_search: HybridSearch,
        vector_backend: VectorSearchBackend,
        query_encoder: QueryEncoder,
        manifest_path: str | Path = "data/published_versions.json",
        published_versions_loader: Callable[[str], Mapping[str, int]] | None = None,
        query_rewriter: QueryRewriter | None = None,
        hyde_generator: HyDEGenerator | None = None,
        reranker: Reranker | None = None,
        query_classifier: QueryClassifier | None = None,
        graph_repository=None,
        graph_extractor: GraphExtractor | None = None,
        enable_query_rewriting: bool = False,
        enable_hyde: bool = False,
        enable_reranker: bool = False,
        max_rewrites: int = 2,
        rerank_candidate_count: int = 40,
        reranker_timeout_seconds: float = 2.0,
        max_chunks_per_doc: int | None = None,
        enable_graph_chunk_fusion: bool = True,
        graph_rrf_weight: float = 0.75,
        graph_min_score: float = 0.0,
        enable_neighbor_expansion: bool = True,
    ) -> None:
        if max_rewrites < 0 or max_rewrites > 2 or rerank_candidate_count < 1 or reranker_timeout_seconds <= 0:
            raise ValueError("max_rewrites must be 0-2 and reranker settings must be positive")
        if max_chunks_per_doc is not None and (isinstance(max_chunks_per_doc, bool) or max_chunks_per_doc < 1):
            raise ValueError("max_chunks_per_doc must be a positive integer or None")
        if isinstance(graph_rrf_weight, bool) or graph_rrf_weight < 0:
            raise ValueError("graph_rrf_weight must be a non-negative number")
        if enable_query_rewriting and query_rewriter is None:
            raise ValueError("Query rewriting requires a query_rewriter")
        if enable_hyde and hyde_generator is None:
            raise ValueError("HyDE requires a hyde_generator")
        if enable_reranker and reranker is None:
            raise ValueError("Reranking requires a reranker")
        self.hybrid_search = hybrid_search
        self.timings = hybrid_search.timings
        self.vector_backend = vector_backend
        self.query_encoder = query_encoder
        self.manifest_path = Path(manifest_path)
        self.published_versions_loader = published_versions_loader
        self.query_rewriter = query_rewriter
        self.hyde_generator = hyde_generator
        self.reranker = reranker
        self.query_classifier = query_classifier or QueryClassifier()
        self._route_by_classifier = query_classifier is not None
        self.graph_repository = graph_repository
        self.graph_extractor = graph_extractor
        self.enable_query_rewriting = enable_query_rewriting
        self.enable_hyde = enable_hyde
        self.enable_reranker = enable_reranker
        self.max_rewrites = max_rewrites
        self.rerank_candidate_count = rerank_candidate_count
        self.reranker_timeout_seconds = reranker_timeout_seconds
        self.max_chunks_per_doc = max_chunks_per_doc
        self.enable_graph_chunk_fusion = enable_graph_chunk_fusion
        self.graph_rrf_weight = float(graph_rrf_weight)
        self.graph_min_score = float(graph_min_score)
        self.enable_neighbor_expansion = bool(enable_neighbor_expansion)
        self._graph_query_kwargs: set[str] = set()
        if graph_repository is not None:
            try:
                sig = inspect.signature(graph_repository.query_policy_rules)
                self._graph_query_kwargs = {
                    name
                    for name, param in sig.parameters.items()
                    if param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                }
            except (TypeError, ValueError):
                self._graph_query_kwargs = set()
        self._reranker_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="retrieval-reranker")
            if enable_reranker
            else None
        )
        self._graph_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="retrieval-graph")
            if graph_repository is not None
            else None
        )
        self._reranker_future: Future[list[float]] | None = None
        self._reranker_lock = Lock()

    def search(
        self,
        query: str | Query,
        *,
        limit: int = 10,
        merchant_id: str,
        history: list[str] | None = None,
    ) -> list[RetrievalResult]:
        rag_results, _ = self._search_internal(
            query,
            limit=limit,
            merchant_id=merchant_id,
            history=history,
            graph_future=None,
        )
        return rag_results

    def _search_internal(
        self,
        query: str | Query,
        *,
        limit: int = 10,
        merchant_id: str,
        history: list[str] | None = None,
        graph_future: Future[list] | None = None,
        published_versions: dict[str, int] | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> tuple[list[RetrievalResult], list]:
        if limit <= 0:
            raise ValueError("limit must be greater than zero")
        merchant_id = _require_merchant_id(merchant_id)
        search_started = perf_counter()
        query_model = self.prepare_query(query, history=history)
        query_text = query_model.rewritten_query or query_model.query
        if published_versions is None:
            with self.timings.measure("manifest.load_published_versions"):
                published_versions = self._load_published_versions(merchant_id)
        if not published_versions:
            graph_results = graph_future.result() if graph_future is not None else []
            self.timings.record("search.total", perf_counter() - search_started)
            log_event(
                _LOGGER,
                "rag.retrieval.completed",
                status="empty_index",
                result_count=0,
                duration_ms=round((perf_counter() - search_started) * 1000, 2),
            )
            return [], graph_results

        effective_max_chunks_per_doc = (
            self.max_chunks_per_doc
            if self.max_chunks_per_doc is not None and "MultiDoc" in query_model.status_worthy
            else None
        )
        candidate_count = max(limit, self.rerank_candidate_count) if self.enable_reranker else limit
        if effective_max_chunks_per_doc is not None:
            candidate_count = max(candidate_count, limit * 4)

        subqueries: list[str] = []
        should_decompose = (
            self.enable_query_rewriting
            and "MultiDoc" in query_model.status_worthy
            and callable(getattr(self.query_rewriter, "decompose", None))
        )
        if should_decompose:
            try:
                with self.timings.measure("query_decompose"):
                    subqueries = self.query_rewriter.decompose(query_text, max_subqueries=3)
            except Exception:
                _LOGGER.exception("Query decomposition failed; continuing without sub-queries")
                subqueries = []

        queries = [query_text]
        should_rewrite = self.enable_query_rewriting and (
            not self._route_by_classifier or "QueryRewrite" in query_model.status_worthy
        )
        if should_rewrite:
            try:
                with self.timings.measure("query_rewrite"):
                    if history and isinstance(self.query_rewriter, LLMQueryRewriter):
                        rewrites = self.query_rewriter.rewrite(
                            query_text,
                            max_queries=self.max_rewrites,
                            history=history,
                        )
                    else:
                        rewrites = self.query_rewriter.rewrite(query_text, max_queries=self.max_rewrites)
                if "QueryRewrite" in query_model.status_worthy and rewrites:
                    query_model.rewritten_query = rewrites[0]
                queries.extend(self._unique_queries(query_text, rewrites, self.max_rewrites))
            except Exception:
                _LOGGER.exception("Query rewriting failed; continuing with the original query")

        ranked_lists: list[list[HybridSearchResult]] = []
        list_weights: list[float] = []
        encoded_by_query: dict[str, list[float] | None] = {}
        if precomputed_query_vector is not None:
            encoded_by_query[query_text] = precomputed_query_vector

        def _encode_cached(text_to_encode: str) -> list[float] | None:
            if text_to_encode in encoded_by_query:
                return encoded_by_query[text_to_encode]
            try:
                with self.timings.measure("embedding.query"):
                    vec = self.query_encoder.encode(text_to_encode)
            except Exception:
                _LOGGER.exception("Query embedding failed; continuing with keyword retrieval")
                vec = None
            encoded_by_query[text_to_encode] = vec
            return vec

        for search_query in queries:
            query_vector = _encode_cached(search_query)
            with self.timings.measure("search.hybrid_wall"):
                ranked_lists.append(
                    self.hybrid_search.search(
                        search_query,
                        query_vector=query_vector,
                        published_versions=published_versions,
                        merchant_id=merchant_id,
                        limit=candidate_count,
                    )
                )
                list_weights.append(1.0)

        branch_ranked_lists: list[tuple[str, list[HybridSearchResult]]] = []
        if len(subqueries) >= 2:
            branch_limit = max(12, candidate_count // len(subqueries))
            for sub in subqueries:
                sub_vector = _encode_cached(sub)
                with self.timings.measure("search.hybrid_wall"):
                    branch_hits = self.hybrid_search.search(
                        sub,
                        query_vector=sub_vector,
                        published_versions=published_versions,
                        merchant_id=merchant_id,
                        limit=branch_limit,
                    )
                branch_ranked_lists.append((sub, branch_hits))
                ranked_lists.append(branch_hits)
                list_weights.append(1.0)

        should_hyde = (self.enable_hyde and not self._route_by_classifier) or (
            "HYPE" in query_model.status_worthy and self.hyde_generator is not None
        )
        if should_hyde:
            try:
                with self.timings.measure("hyde.generate_document"):
                    hypothetical_document = self.hyde_generator.generate(query_text)
                if hypothetical_document.strip():
                    with self.timings.measure("embedding.hyde"):
                        hyde_vector = self.query_encoder.encode(hypothetical_document)
                    with self.timings.measure("hyde.vector_search"):
                        hyde_hits = self.vector_backend.search(
                            hyde_vector,
                            published_versions=published_versions,
                            merchant_id=merchant_id,
                            limit=candidate_count * self.hybrid_search.oversample_factor,
                        )
                    hyde_hits = [
                        hit
                        for hit in hyde_hits
                        if published_versions.get(hit.doc_id) == hit.version
                        and (hit.metadata or {}).get("merchant_id") == merchant_id
                    ]
                    ranked_lists.append([
                        HybridSearchResult(
                            hit=hit,
                            score=hit.score,
                            keyword_score=None,
                            vector_score=hit.score,
                        )
                        for hit in hyde_hits
                    ])
                    list_weights.append(1.0)
            except Exception:
                _LOGGER.exception("HyDE generation or retrieval failed; continuing without HyDE")

        graph_results = graph_future.result() if graph_future is not None else []
        graph_ranked: list[HybridSearchResult] = []
        graph_fused_count = 0
        if self.enable_graph_chunk_fusion and self.graph_rrf_weight > 0 and graph_results:
            graph_ranked = self._build_graph_ranked_results(
                graph_results,
                ranked_lists=ranked_lists,
                published_versions=published_versions,
                merchant_id=merchant_id,
                max_ids=candidate_count,
            )
            if graph_ranked:
                graph_fused_count = len(graph_ranked)
                ranked_lists.append(graph_ranked)
                list_weights.append(self.graph_rrf_weight)

        with self.timings.measure("search.query_fusion"):
            candidates = self._fuse_candidates(
                ranked_lists,
                limit=candidate_count,
                rrf_k=self.hybrid_search.rrf_k,
                merchant_id=merchant_id,
                weights=list_weights,
            )
        if self.enable_reranker and candidates:
            if len(branch_ranked_lists) >= 2:
                candidates = self._rerank_decomposed_branches(
                    branch_ranked_lists,
                    fallback_candidates=candidates,
                    graph_ranked=graph_ranked,
                    total_budget=max(candidate_count, 45),
                )
            else:
                with self.timings.measure("reranker"):
                    rerank_scores = self._score_with_timeout(query_text, candidates)
                if rerank_scores is not None:
                    if len(rerank_scores) != len(candidates):
                        _LOGGER.error("Reranker returned an unexpected number of scores; using RRF ranking")
                    elif not all(math.isfinite(float(score)) for score in rerank_scores):
                        _LOGGER.error("Reranker returned a non-finite score; using RRF ranking")
                    else:
                        candidates = [
                            RetrievalResult(
                                hit=result.hit,
                                score=result.score,
                                keyword_score=result.keyword_score,
                                vector_score=result.vector_score,
                                rerank_score=float(score),
                            )
                            for result, score in zip(candidates, rerank_scores)
                        ]
                        candidates.sort(key=lambda result: result.rerank_score, reverse=True)
        results = self._apply_doc_diversity_cap(
            candidates,
            limit=limit,
            max_chunks_per_doc=effective_max_chunks_per_doc,
        )
        if self.enable_neighbor_expansion and results:
            results = self._expand_policy_neighbors(
                results,
                limit=limit,
                merchant_id=merchant_id,
                max_chunks_per_doc=effective_max_chunks_per_doc,
            )
        elapsed_ms = round((perf_counter() - search_started) * 1000, 2)
        self.timings.record("search.total", elapsed_ms / 1000)
        log_event(
            _LOGGER,
            "rag.retrieval.completed",
            status="succeeded" if results else "not_found",
            result_count=len(results),
            query_variant_count=len(queries),
            reranker_enabled=self.enable_reranker,
            graph_retrieval_enabled=self.graph_repository is not None,
            graph_fused_chunk_count=graph_fused_count,
            duration_ms=elapsed_ms,
        )
        return results, graph_results

    def _run_graph_retrieval(
        self,
        query_model: Query,
        *,
        merchant_id: str,
        limit: int,
        published_versions: dict[str, int] | None = None,
        query_vector: list[float] | None = None,
    ) -> list:
        try:
            with self.timings.measure("graph.query_extraction"):
                graph_query = self.graph_extractor.extract_query(
                    query_model.rewritten_query or query_model.query
                )
            query_model.graph_query = graph_query
            optional_kwargs: dict[str, object] = {}
            if "published_versions" in self._graph_query_kwargs and published_versions is not None:
                optional_kwargs["published_versions"] = published_versions
            if "query_vector" in self._graph_query_kwargs and query_vector is not None:
                optional_kwargs["query_vector"] = query_vector
            if "min_score" in self._graph_query_kwargs and self.graph_min_score > 0:
                optional_kwargs["min_score"] = self.graph_min_score
            with self.timings.measure("graph.neo4j_query"):
                graph_results = self.graph_repository.query_policy_rules(
                    graph_query,
                    merchant_id=merchant_id,
                    limit=limit,
                    **optional_kwargs,
                )
                return [
                    result
                    for result in graph_results
                    if result.rule is not None and result.rule.merchant_id == merchant_id
                ]
        except Exception:
            _LOGGER.exception("Graph retrieval failed; returning text retrieval results")
            return []

    def _rerank_decomposed_branches(
        self,
        branch_ranked_lists: Sequence[tuple[str, list[HybridSearchResult]]],
        *,
        fallback_candidates: list[RetrievalResult],
        graph_ranked: Sequence[HybridSearchResult] = (),
        total_budget: int,
    ) -> list[RetrievalResult]:
        """Rerank decomposed sub-queries + graph chunks within total_budget and merge round-robin."""
        per_branch = max(8, min(15, total_budget // max(1, len(branch_ranked_lists))))
        graph_reserve = min(3, len(graph_ranked))
        branch_batches: list[tuple[str, list[RetrievalResult]]] = []
        for sub_query, hits in branch_ranked_lists:
            hybrid_quota = max(1, per_branch - graph_reserve) if graph_reserve else per_branch
            selected_branch: list[RetrievalResult] = []
            seen_branch: set[tuple[str, int, str]] = set()
            for item in hits[:hybrid_quota]:
                key = (item.hit.doc_id, item.hit.version, item.hit.chunk_id)
                if key in seen_branch:
                    continue
                seen_branch.add(key)
                selected_branch.append(
                    RetrievalResult(
                        hit=item.hit,
                        score=item.score,
                        keyword_score=item.keyword_score,
                        vector_score=item.vector_score,
                    )
                )
            for g_item in graph_ranked:
                if len(selected_branch) >= per_branch:
                    break
                key = (g_item.hit.doc_id, g_item.hit.version, g_item.hit.chunk_id)
                if key in seen_branch:
                    continue
                seen_branch.add(key)
                selected_branch.append(
                    RetrievalResult(
                        hit=g_item.hit,
                        score=g_item.score,
                        keyword_score=g_item.keyword_score,
                        vector_score=g_item.vector_score,
                    )
                )
            for item in hits[hybrid_quota:]:
                if len(selected_branch) >= per_branch:
                    break
                key = (item.hit.doc_id, item.hit.version, item.hit.chunk_id)
                if key in seen_branch:
                    continue
                seen_branch.add(key)
                selected_branch.append(
                    RetrievalResult(
                        hit=item.hit,
                        score=item.score,
                        keyword_score=item.keyword_score,
                        vector_score=item.vector_score,
                    )
                )
            branch_batches.append((sub_query, selected_branch))

        branch_outputs: list[list[RetrievalResult]] = []
        any_scored = False
        score_pairs_fn = getattr(self.reranker, "score_pairs", None)
        if callable(score_pairs_fn):
            flat_pairs = [
                (sub_query, cand.hit)
                for sub_query, cands in branch_batches
                for cand in cands
            ]
            if flat_pairs:
                with self.timings.measure("reranker"):
                    flat_scores = self._run_reranker_with_timeout(score_pairs_fn, flat_pairs)
                if (
                    flat_scores is not None
                    and len(flat_scores) == len(flat_pairs)
                    and all(math.isfinite(float(s)) for s in flat_scores)
                ):
                    any_scored = True
                    offset = 0
                    for _, cands in branch_batches:
                        branch_scores = flat_scores[offset : offset + len(cands)]
                        offset += len(cands)
                        scored = [
                            RetrievalResult(
                                hit=cand.hit,
                                score=cand.score,
                                keyword_score=cand.keyword_score,
                                vector_score=cand.vector_score,
                                rerank_score=float(score),
                            )
                            for cand, score in zip(cands, branch_scores)
                        ]
                        scored.sort(key=lambda r: r.rerank_score, reverse=True)
                        branch_outputs.append(scored)
        else:
            deadline = perf_counter() + self.reranker_timeout_seconds
            timed_out = False
            for sub_query, branch_candidates in branch_batches:
                if not branch_candidates:
                    branch_outputs.append([])
                    continue
                remaining = deadline - perf_counter()
                if timed_out or remaining <= 0:
                    branch_outputs.append(branch_candidates)
                    continue
                with self.timings.measure("reranker"):
                    scores = self._score_with_timeout(
                        sub_query,
                        branch_candidates,
                        timeout_seconds=remaining,
                    )
                if (
                    scores is not None
                    and len(scores) == len(branch_candidates)
                    and all(math.isfinite(float(s)) for s in scores)
                ):
                    any_scored = True
                    scored = [
                        RetrievalResult(
                            hit=cand.hit,
                            score=cand.score,
                            keyword_score=cand.keyword_score,
                            vector_score=cand.vector_score,
                            rerank_score=float(score),
                        )
                        for cand, score in zip(branch_candidates, scores)
                    ]
                    scored.sort(key=lambda r: r.rerank_score, reverse=True)
                    branch_outputs.append(scored)
                else:
                    timed_out = True
                    branch_outputs.append(branch_candidates)

        if not any_scored:
            return fallback_candidates

        merged: list[RetrievalResult] = []
        seen: set[tuple[str, int, str]] = set()
        max_len = max((len(b) for b in branch_outputs), default=0)
        for pos in range(max_len):
            for branch in branch_outputs:
                if pos >= len(branch):
                    continue
                item = branch[pos]
                key = (item.hit.doc_id, item.hit.version, item.hit.chunk_id)
                if key not in seen:
                    seen.add(key)
                    merged.append(item)
        for item in fallback_candidates:
            key = (item.hit.doc_id, item.hit.version, item.hit.chunk_id)
            if key not in seen:
                seen.add(key)
                merged.append(item)
        return merged

    def _expand_policy_neighbors(
        self,
        results: list[RetrievalResult],
        *,
        limit: int,
        merchant_id: str,
        max_chunks_per_doc: int | None,
    ) -> list[RetrievalResult]:
        """Pull adjacent chunks of top matched policy docs into free or low-relevance tail slots."""
        fetch_doc_chunks = getattr(self.vector_backend, "get_doc_chunks", None)
        if not callable(fetch_doc_chunks) or not results:
            return results
        scored = [r.rerank_score for r in results if r.rerank_score is not None]
        top_score = max(scored) if scored else None
        if top_score is None and len(results) >= limit:
            return results

        replaceable = [
            idx
            for idx, item in enumerate(results)
            if item.rerank_score is not None and (top_score - item.rerank_score) > 2.0
        ]
        anchor_items: list[RetrievalResult] = []
        anchor_doc_ids: set[str] = set()
        for item in results:
            if top_score is not None and item.rerank_score is not None and (top_score - item.rerank_score) > 1.0:
                continue
            if item.hit.doc_id not in anchor_doc_ids:
                anchor_doc_ids.add(item.hit.doc_id)
                anchor_items.append(item)
            if len(anchor_items) >= 2:
                break
        replaceable = [idx for idx in replaceable if results[idx].hit.doc_id not in anchor_doc_ids]
        open_slots = max(0, limit - len(results))
        available_capacity = open_slots + len(replaceable)
        if available_capacity <= 0 or not anchor_items:
            return results

        seen_keys = {(item.hit.doc_id, item.hit.version, item.hit.chunk_index) for item in results}
        doc_counts: dict[str, int] = defaultdict(int)
        for item in results:
            doc_counts[item.hit.doc_id] += 1

        added_neighbors: list[RetrievalResult] = []
        for anchor in anchor_items:
            if len(added_neighbors) >= available_capacity:
                break
            if max_chunks_per_doc is not None and doc_counts[anchor.hit.doc_id] >= max_chunks_per_doc:
                continue
            neighbor_indices = [
                idx
                for idx in (anchor.hit.chunk_index - 1, anchor.hit.chunk_index + 1)
                if idx >= 0 and (anchor.hit.doc_id, anchor.hit.version, idx) not in seen_keys
            ]
            if not neighbor_indices:
                continue
            try:
                fetched = fetch_doc_chunks(
                    anchor.hit.doc_id,
                    version=anchor.hit.version,
                    chunk_indices=neighbor_indices,
                    merchant_id=merchant_id,
                )
            except Exception:
                _LOGGER.debug("Neighbor chunk expansion fetch failed; skipping", exc_info=True)
                continue
            for hit in fetched:
                key = (hit.doc_id, hit.version, hit.chunk_index)
                if key in seen_keys:
                    continue
                if max_chunks_per_doc is not None and doc_counts[hit.doc_id] >= max_chunks_per_doc:
                    break
                seen_keys.add(key)
                doc_counts[hit.doc_id] += 1
                added_neighbors.append(
                    RetrievalResult(
                        hit=hit,
                        score=max(0.0, anchor.score * 0.9),
                        keyword_score=None,
                        vector_score=hit.score,
                        rerank_score=None,
                    )
                )
                if len(added_neighbors) >= available_capacity:
                    break

        if not added_neighbors:
            return results

        trimmed = list(results)
        for idx in reversed(replaceable):
            if len(trimmed) + len(added_neighbors) <= limit:
                break
            trimmed.pop(idx)
        return (trimmed + added_neighbors)[:limit]

    @staticmethod
    def _extract_graph_chunk_ids(graph_results: Sequence, *, max_ids: int) -> list[str]:
        if max_ids <= 0:
            return []
        ordered_ids: list[str] = []
        seen: set[str] = set()
        for result in graph_results:
            candidates: list[str] = []
            rule = getattr(result, "rule", None)
            if rule is not None:
                candidates.extend(getattr(rule, "source_chunks", None) or ())
                source_chunk_id = getattr(rule, "source_chunk_id", None)
                if source_chunk_id:
                    candidates.append(source_chunk_id)
            evidence = getattr(result, "evidence", None)
            if evidence is not None:
                candidates.extend(getattr(evidence, "source_chunks", None) or ())
            for raw_id in candidates:
                cleaned = str(raw_id or "").strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    ordered_ids.append(cleaned)
                    if len(ordered_ids) >= max_ids:
                        return ordered_ids
        return ordered_ids

    def _build_graph_ranked_results(
        self,
        graph_results: Sequence,
        *,
        ranked_lists: Sequence[list[HybridSearchResult]],
        published_versions: dict[str, int],
        merchant_id: str,
        max_ids: int,
    ) -> list[HybridSearchResult]:
        chunk_ids = self._extract_graph_chunk_ids(graph_results, max_ids=max_ids)
        if not chunk_ids:
            return []

        hits_by_chunk_id: dict[str, SearchHit] = {}
        for results in ranked_lists:
            for item in results:
                hit = item.hit
                if (
                    hit.chunk_id not in hits_by_chunk_id
                    and published_versions.get(hit.doc_id) == hit.version
                    and (hit.metadata or {}).get("merchant_id") == merchant_id
                ):
                    hits_by_chunk_id[hit.chunk_id] = hit

        missing_ids = [cid for cid in chunk_ids if cid not in hits_by_chunk_id]
        fetch_fn = getattr(self.vector_backend, "get_by_chunk_ids", None)
        if missing_ids and callable(fetch_fn):
            try:
                with self.timings.measure("graph.fetch_source_chunks"):
                    fetched_hits = fetch_fn(
                        missing_ids,
                        published_versions=published_versions,
                        merchant_id=merchant_id,
                    )
                for hit in fetched_hits:
                    if (
                        published_versions.get(hit.doc_id) == hit.version
                        and (hit.metadata or {}).get("merchant_id") == merchant_id
                    ):
                        hits_by_chunk_id.setdefault(hit.chunk_id, hit)
            except Exception:
                _LOGGER.exception("Fetching graph source chunks failed; continuing without missing graph chunks")

        return [
            HybridSearchResult(
                hit=hits_by_chunk_id[cid],
                score=hits_by_chunk_id[cid].score,
                keyword_score=None,
                vector_score=None,
            )
            for cid in chunk_ids
            if cid in hits_by_chunk_id
        ]

    def retrieve(
        self,
        query: str | Query,
        *,
        limit: int = 10,
        merchant_id: str,
        history: list[str] | None = None,
        reset_timings: bool = True,
    ) -> RetrieveResult:
        """Return text retrieval results and, when configured, matching graph rules."""
        merchant_id = _require_merchant_id(merchant_id)
        if reset_timings:
            self.timings.reset()
        retrieve_started = perf_counter()
        with self.timings.measure("query.prepare"):
            query_model = self.prepare_query(query, history=history)

        should_run_graph = "GraphRag" in query_model.status_worthy and self.graph_repository is not None
        if should_run_graph and self.graph_extractor is None:
            raise ValueError("Graph retrieval requires a graph_extractor")

        with self.timings.measure("manifest.load_published_versions"):
            published_versions = self._load_published_versions(merchant_id)
        query_text = query_model.rewritten_query or query_model.query
        precomputed_query_vector: list[float] | None = None
        if published_versions or should_run_graph:
            try:
                with self.timings.measure("embedding.query"):
                    precomputed_query_vector = self.query_encoder.encode(query_text)
            except Exception:
                _LOGGER.exception("Query embedding failed; continuing with keyword retrieval")
                precomputed_query_vector = None

        graph_future: Future[list] | None = None
        if should_run_graph and self._graph_executor is not None:
            graph_future = self._graph_executor.submit(
                copy_context().run,
                self._run_graph_retrieval,
                query_model,
                merchant_id=merchant_id,
                limit=limit,
                published_versions=published_versions,
                query_vector=precomputed_query_vector,
            )

        with self.timings.measure("search.text_pipeline"):
            rag_results, graph_results = self._search_internal(
                query_model,
                limit=limit,
                merchant_id=merchant_id,
                history=history,
                graph_future=graph_future,
                published_versions=published_versions,
                precomputed_query_vector=precomputed_query_vector,
            )

        if should_run_graph and graph_future is None:
            graph_results = self._run_graph_retrieval(
                query_model,
                merchant_id=merchant_id,
                limit=limit,
                published_versions=published_versions,
                query_vector=precomputed_query_vector,
            )

        score_candidates = [result.score for result in rag_results]
        score_candidates.extend(result.score for result in graph_results)
        result = RetrieveResult(
            graph_doc=graph_results,
            rag_doc=rag_results,
            score=max(score_candidates, default=0.0),
        )
        self.timings.record("retrieval.total", perf_counter() - retrieve_started)
        return result

    def prepare_query(self, query: str | Query, *, history: list[str] | None = None) -> Query:
        """Build the query model and attach tokens using the active BM25 tokenizer."""
        if isinstance(query, Query) and query.status_worthy:
            result = query
        else:
            with self.timings.measure("query.classification"):
                result = self.query_classifier.classify(query, history=history)
        keyword_tokenizer = getattr(self.hybrid_search.keyword_backend, "tokenizer", None)
        if keyword_tokenizer is not None:
            search_text = result.rewritten_query or result.query
            with self.timings.measure("query.tokenization"):
                result.bm25_tokens = keyword_tokenizer.tokenize(search_text).split()
        return result

    @staticmethod
    def _apply_doc_diversity_cap(
        candidates: Sequence[RetrievalResult],
        *,
        limit: int,
        max_chunks_per_doc: int | None,
    ) -> list[RetrievalResult]:
        """Keep ranked order while capping chunks per doc_id, backfilling if needed to reach limit."""
        if max_chunks_per_doc is None:
            return list(candidates[:limit])
        selected: list[RetrievalResult] = []
        overflow: list[RetrievalResult] = []
        counts: dict[str, int] = defaultdict(int)
        for item in candidates:
            doc_id = item.hit.doc_id
            if counts[doc_id] < max_chunks_per_doc:
                selected.append(item)
                counts[doc_id] += 1
                if len(selected) >= limit:
                    return selected
            else:
                overflow.append(item)
        if len(selected) < limit and overflow:
            selected.extend(overflow[: limit - len(selected)])
        return selected

    @staticmethod
    def _unique_queries(original: str, rewrites: list[str], maximum: int) -> list[str]:
        if maximum <= 0:
            return []
        seen = {original.strip().casefold()}
        unique = []
        for rewritten in rewrites:
            candidate = rewritten.strip()
            if candidate and candidate.casefold() not in seen:
                unique.append(candidate)
                seen.add(candidate.casefold())
            if len(unique) >= maximum:
                break
        return unique

    @staticmethod
    def _fuse_candidates(
        ranked_lists: Sequence[list[HybridSearchResult]],
        *,
        limit: int,
        rrf_k: int = 60,
        merchant_id: str,
        weights: Sequence[float] | None = None,
    ) -> list[RetrievalResult]:
        merchant_id = _require_merchant_id(merchant_id)
        list_weights = (
            list(weights) if weights is not None else [1.0] * len(ranked_lists)
        )
        if len(list_weights) != len(ranked_lists):
            raise ValueError("weights must match the length of ranked_lists")
        fused_scores: dict[tuple[str, int, str], float] = defaultdict(float)
        selected_hits: dict[tuple[str, int, str], SearchHit] = {}
        keyword_scores: dict[tuple[str, int, str], float] = {}
        vector_scores: dict[tuple[str, int, str], float] = {}
        for results, weight in zip(ranked_lists, list_weights):
            if weight <= 0:
                continue
            for rank, result in enumerate(results, start=1):
                hit = result.hit
                if (hit.metadata or {}).get("merchant_id") != merchant_id:
                    continue
                key = (hit.doc_id, hit.version, hit.chunk_id)
                fused_scores[key] += weight / (rrf_k + rank)
                selected_hits.setdefault(key, hit)
                if result.keyword_score is not None:
                    keyword_scores[key] = max(keyword_scores.get(key, result.keyword_score), result.keyword_score)
                if result.vector_score is not None:
                    vector_scores[key] = max(vector_scores.get(key, result.vector_score), result.vector_score)
        keys = sorted(fused_scores, key=fused_scores.get, reverse=True)[:limit]
        return [
            RetrievalResult(
                hit=selected_hits[key],
                score=fused_scores[key],
                keyword_score=keyword_scores.get(key),
                vector_score=vector_scores.get(key),
            )
            for key in keys
        ]

    def _score_with_timeout(
        self,
        query: str,
        results: list[RetrievalResult],
        *,
        timeout_seconds: float | None = None,
    ) -> list[float] | None:
        return self._run_reranker_with_timeout(
            self.reranker.score,
            query,
            [result.hit for result in results],
            timeout_seconds=timeout_seconds,
        )

    def _run_reranker_with_timeout(
        self,
        score_fn: Callable[..., list[float]],
        *args,
        timeout_seconds: float | None = None,
    ) -> list[float] | None:
        executor = self._reranker_executor
        if executor is None:
            return None
        timeout = self.reranker_timeout_seconds if timeout_seconds is None else timeout_seconds
        if timeout <= 0:
            _LOGGER.warning("Reranker timeout budget exhausted; using RRF ranking")
            return None
        with self._reranker_lock:
            if self._reranker_future is not None and not self._reranker_future.done():
                _LOGGER.warning("Previous reranker call is still running; using RRF ranking")
                return None
            future = executor.submit(copy_context().run, score_fn, *args)
            self._reranker_future = future
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            _LOGGER.warning("Reranker timed out; using RRF ranking")
            return None
        except Exception:
            _LOGGER.exception("Reranker failed; using RRF ranking")
            return None
        finally:
            if future.done():
                with self._reranker_lock:
                    if self._reranker_future is future:
                        self._reranker_future = None

    def _load_published_versions(self, merchant_id: str) -> dict[str, int]:
        merchant_id = _require_merchant_id(merchant_id)
        # PostgreSQL is the authoritative tenant-scoped source. A global
        # manifest must never be treated as a tenant allowlist.
        if self.published_versions_loader is not None:
            try:
                return {
                    str(doc_id): int(version)
                    for doc_id, version in self.published_versions_loader(merchant_id).items()
                    if isinstance(version, int) and not isinstance(version, bool) and version > 0
                }
            except Exception:
                _LOGGER.exception("Unable to load published versions for merchant")
                return {}
        try:
            with self.manifest_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
            if not isinstance(payload, dict):
                raise TypeError("Published version manifest must be a JSON object")
            versions = {}
            for doc_id, value in payload.items():
                if not isinstance(value, dict) or value.get("merchant_id") != merchant_id:
                    continue
                raw_version = value.get("version", value.get("version_number"))
                if isinstance(raw_version, int) and not isinstance(raw_version, bool) and raw_version > 0:
                    versions[str(doc_id)] = raw_version
                else:
                    raise ValueError(f"Invalid published version for {doc_id}")
            return versions
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            _LOGGER.exception("Unable to read tenant-scoped published versions manifest: %s", self.manifest_path)
            return {}

    def close(self) -> None:
        self.hybrid_search.close()
        if self._reranker_executor is not None:
            self._reranker_executor.shutdown(wait=False, cancel_futures=True)
        if self._graph_executor is not None:
            self._graph_executor.shutdown(wait=False, cancel_futures=True)


def _require_merchant_id(merchant_id: str | None) -> str:
    if not isinstance(merchant_id, str) or not merchant_id.strip():
        raise ValueError("merchant_id is required")
    return merchant_id.strip()
