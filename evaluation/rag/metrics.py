"""Deterministic retrieval evaluation metrics (Hit@K, Recall@K, Precision@K, MRR@K, NDCG@K)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any

from evaluation.rag.dataset import EvalQuestion

DEFAULT_K_VALUES: tuple[int, ...] = (1, 3, 5, 10)
METRIC_NAMES: tuple[str, ...] = ("hit_rate", "recall", "precision", "mrr", "ndcg")


def normalize_k_values(k_values: Sequence[int] | None) -> tuple[int, ...]:
    """Validate and sort positive unique cutoff values."""
    values = DEFAULT_K_VALUES if k_values is None else tuple(k_values)
    if not values:
        raise ValueError("k_values must not be empty")
    cleaned: list[int] = []
    for k in values:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"K cutoff must be a positive integer, got {k!r}")
        if k not in cleaned:
            cleaned.append(k)
    return tuple(sorted(cleaned))


def _canonical_doc_name(raw: str, doc_source_names: Mapping[str, str] | None = None) -> str:
    cleaned = raw.strip()
    if doc_source_names and cleaned in doc_source_names:
        cleaned = doc_source_names[cleaned]
    return Path(cleaned).name.casefold()


def compute_ranking_metrics(
    ranked_keys: Sequence[Hashable],
    relevant_keys: set[Hashable] | frozenset[Hashable],
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> dict[int, dict[str, float]]:
    """Compute binary-relevance IR metrics at each cutoff K without leaking past rank K."""
    cutoffs = normalize_k_values(k_values)
    relevant_count = len(relevant_keys)
    results: dict[int, dict[str, float]] = {}

    for k in cutoffs:
        if relevant_count == 0:
            results[k] = {name: 0.0 for name in METRIC_NAMES}
            continue

        # Slice to the Top-K retrieved slots first, then dedupe so each unique
        # relevant doc/chunk is credited once at its first rank within 1..K.
        seen: set[Hashable] = set()
        hit_positions: list[int] = []
        for rank, item in enumerate(ranked_keys[:k], start=1):
            if item in seen:
                continue
            seen.add(item)
            if item in relevant_keys:
                hit_positions.append(rank)

        hits = len(hit_positions)
        hit_rate = 1.0 if hits > 0 else 0.0
        recall = hits / relevant_count
        precision = hits / k
        mrr = (1.0 / hit_positions[0]) if hit_positions else 0.0

        dcg = sum(1.0 / math.log2(rank + 1) for rank in hit_positions)
        ideal_hits = min(relevant_count, k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0

        results[k] = {
            "hit_rate": hit_rate,
            "recall": recall,
            "precision": precision,
            "mrr": mrr,
            "ndcg": ndcg,
        }
    return results


def _extract_retrieved_chunks(
    run_result: Mapping[str, Any],
    doc_source_names: Mapping[str, str],
) -> list[dict[str, Any]]:
    output = run_result.get("output") or {}
    rag_docs = output.get("rag_documents") or []
    items: list[dict[str, Any]] = []
    for rank, doc in enumerate(rag_docs, start=1):
        doc_id = str(doc.get("doc_id") or "").strip()
        source_name = doc_source_names.get(doc_id, "")
        canonical_doc = _canonical_doc_name(doc_id, doc_source_names) if doc_id else ""
        raw_index = doc.get("chunk_index")
        chunk_index = raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else None
        chunk_id = str(doc.get("chunk_id") or "").strip()
        raw_rerank = doc.get("rerank_score")
        rerank_score = (
            float(raw_rerank)
            if isinstance(raw_rerank, (int, float)) and not isinstance(raw_rerank, bool)
            else None
        )
        items.append(
            {
                "rank": rank,
                "doc_id": doc_id,
                "source_name": Path(source_name).name if source_name else doc_id,
                "canonical_doc": canonical_doc,
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "score": float(doc.get("score") or 0.0),
                "rerank_score": rerank_score,
            }
        )
    return items


def _score_chunk_level(
    question: EvalQuestion,
    retrieved: Sequence[dict[str, Any]],
    doc_source_names: Mapping[str, str],
    cutoffs: tuple[int, ...],
) -> tuple[dict[int, dict[str, float]], int | None, list[str]]:
    relevant_keys: set[Hashable] = set()
    label_lookup: dict[Hashable, str] = {}

    for chunk_id in question.expected_chunk_ids:
        key: Hashable = ("id", chunk_id)
        relevant_keys.add(key)
        label_lookup[key] = chunk_id

    for ref in question.expected_chunks:
        canonical_doc = _canonical_doc_name(ref.doc, doc_source_names)
        key = ("ref", canonical_doc, ref.chunk_index)
        relevant_keys.add(key)
        label_lookup[key] = f"{Path(ref.doc).name}#{ref.chunk_index}"

    ranked_keys: list[Hashable] = []
    matched_keys: set[Hashable] = set()
    first_rank: int | None = None
    max_k = cutoffs[-1]

    for item in retrieved:
        id_key: Hashable = ("id", item["chunk_id"])
        ref_key: Hashable | None = (
            ("ref", item["canonical_doc"], item["chunk_index"])
            if item["canonical_doc"] and item["chunk_index"] is not None
            else None
        )
        if item["chunk_id"] and id_key in relevant_keys:
            chosen: Hashable = id_key
        elif ref_key is not None and ref_key in relevant_keys:
            chosen = ref_key
        elif item["chunk_id"]:
            chosen = ("miss_id", item["chunk_id"])
        elif ref_key is not None:
            chosen = ("miss_ref", item["canonical_doc"], item["chunk_index"])
        else:
            chosen = ("miss_rank", item["rank"])

        ranked_keys.append(chosen)
        if chosen in relevant_keys and item["rank"] <= max_k:
            matched_keys.add(chosen)
            if first_rank is None:
                first_rank = item["rank"]

    metrics = compute_ranking_metrics(ranked_keys, relevant_keys, cutoffs)
    missed = [label for key, label in label_lookup.items() if key not in matched_keys]
    return metrics, first_rank, missed


def _score_doc_level(
    question: EvalQuestion,
    retrieved: Sequence[dict[str, Any]],
    doc_source_names: Mapping[str, str],
    cutoffs: tuple[int, ...],
) -> tuple[dict[int, dict[str, float]], int | None]:
    relevant_docs: set[Hashable] = {
        _canonical_doc_name(doc, doc_source_names) for doc in question.expected_docs
    }
    ranked_docs: list[Hashable] = [
        item["canonical_doc"] or f"__missing_doc_{item['rank']}" for item in retrieved
    ]
    max_k = cutoffs[-1]
    first_rank = next(
        (
            item["rank"]
            for item in retrieved
            if item["rank"] <= max_k and item["canonical_doc"] in relevant_docs
        ),
        None,
    )
    return compute_ranking_metrics(ranked_docs, relevant_docs, cutoffs), first_rank


def _aggregate_metric_rows(
    rows: Sequence[dict[int, dict[str, float]]],
    cutoffs: tuple[int, ...],
) -> dict[str, Any]:
    if not rows:
        return {"evaluated_queries": 0, "metrics_by_k": {}}
    metrics_by_k: dict[str, dict[str, float]] = {}
    count = len(rows)
    for k in cutoffs:
        metrics_by_k[str(k)] = {
            metric: round(sum(row[k][metric] for row in rows) / count, 4)
            for metric in METRIC_NAMES
        }
    return {"evaluated_queries": count, "metrics_by_k": metrics_by_k}


def _extract_graph_source_chunk_ids(run_result: Mapping[str, Any]) -> list[str]:
    output = run_result.get("output") or {}
    raw_graph_docs = output.get("graph_documents") or ()
    seen: set[str] = set()
    ordered: list[str] = []
    for doc in raw_graph_docs:
        if not isinstance(doc, Mapping):
            continue
        candidates: list[str] = []
        rule = doc.get("rule")
        if isinstance(rule, Mapping):
            candidates.extend(rule.get("source_chunks") or ())
            if rule.get("source_chunk_id"):
                candidates.append(rule["source_chunk_id"])
        evidence = doc.get("evidence")
        if isinstance(evidence, Mapping):
            candidates.extend(evidence.get("source_chunks") or ())
        for raw_id in candidates:
            cleaned = str(raw_id or "").strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                ordered.append(cleaned)
    return ordered


def evaluate_retrieval(
    runs: Sequence[tuple[EvalQuestion, Mapping[str, Any]]],
    *,
    doc_source_names: Mapping[str, str] | None = None,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    reranker_enabled: bool = False,
) -> dict[str, Any]:
    """Evaluate chunk-level and document-level retrieval metrics across benchmark runs."""
    cutoffs = normalize_k_values(k_values)
    source_map = dict(doc_source_names or {})

    chunk_rows: list[dict[int, dict[str, float]]] = []
    doc_rows: list[dict[int, dict[str, float]]] = []
    category_chunk_rows: dict[str, list[dict[int, dict[str, float]]]] = defaultdict(list)
    category_doc_rows: dict[str, list[dict[int, dict[str, float]]]] = defaultdict(list)
    per_query: list[dict[str, Any]] = []
    reranker_fallback_queries: list[str] = []
    routing_counts: dict[str, int] = defaultdict(int)
    graph_hit_queries = 0
    total_graph_source_chunks = 0
    total_graph_chunks_in_top_k = 0
    max_k = cutoffs[-1]

    for question, run_result in runs:
        retrieved = _extract_retrieved_chunks(run_result, source_map)
        category_key = question.category or "Uncategorized"
        raw_labels = (run_result.get("input") or {}).get("status_worthy")
        status_worthy = (
            [str(label) for label in raw_labels if str(label).strip()]
            if isinstance(raw_labels, Sequence) and not isinstance(raw_labels, (str, bytes))
            else []
        )
        if status_worthy:
            for label in status_worthy:
                routing_counts[label] += 1
        else:
            routing_counts["Unknown"] += 1

        reranker_fallback = bool(
            reranker_enabled
            and retrieved
            and all(item["rerank_score"] is None for item in retrieved)
        )
        if reranker_fallback:
            reranker_fallback_queries.append(question.question_id)

        graph_docs = (run_result.get("output") or {}).get("graph_documents") or ()
        graph_source_ids = _extract_graph_source_chunk_ids(run_result)
        top_k_chunk_ids = {item["chunk_id"] for item in retrieved[:max_k] if item.get("chunk_id")}
        graph_overlap_count = sum(1 for cid in graph_source_ids if cid in top_k_chunk_ids)
        if graph_docs:
            graph_hit_queries += 1
        total_graph_source_chunks += len(graph_source_ids)
        total_graph_chunks_in_top_k += graph_overlap_count

        query_entry: dict[str, Any] = {
            "question_id": question.question_id,
            "category": question.category,
            "question": question.question,
            "status_worthy": status_worthy,
            "retrieved_count": len(retrieved),
            "graph_doc_count": len(graph_docs),
            "graph_source_chunk_count": len(graph_source_ids),
            "graph_overlap_in_top_k": graph_overlap_count,
            "reranker_fallback": reranker_fallback,
            "retrieved_top": [
                {
                    "rank": item["rank"],
                    "source_name": item["source_name"],
                    "doc_id": item["doc_id"],
                    "chunk_index": item["chunk_index"],
                    "chunk_id": item["chunk_id"],
                    "score": round(item["score"], 4),
                    **(
                        {"rerank_score": round(item["rerank_score"], 4)}
                        if item["rerank_score"] is not None
                        else {}
                    ),
                }
                for item in retrieved[:max_k]
            ],
        }

        if question.has_chunk_labels:
            chunk_metrics, first_chunk_rank, missed_chunks = _score_chunk_level(
                question, retrieved, source_map, cutoffs
            )
            chunk_rows.append(chunk_metrics)
            category_chunk_rows[category_key].append(chunk_metrics)
            query_entry["chunk_first_hit_rank"] = first_chunk_rank
            query_entry["chunk_hit_at_max_k"] = chunk_metrics[max_k]["hit_rate"] == 1.0
            query_entry["chunk_recall_at_max_k"] = round(chunk_metrics[max_k]["recall"], 4)
            query_entry["missed_expected_chunks"] = missed_chunks

        if question.has_doc_labels:
            doc_metrics, first_doc_rank = _score_doc_level(
                question, retrieved, source_map, cutoffs
            )
            doc_rows.append(doc_metrics)
            category_doc_rows[category_key].append(doc_metrics)
            query_entry["doc_first_hit_rank"] = first_doc_rank
            query_entry["doc_hit_at_max_k"] = doc_metrics[max_k]["hit_rate"] == 1.0
            query_entry["doc_recall_at_max_k"] = round(doc_metrics[max_k]["recall"], 4)

        per_query.append(query_entry)

    all_categories = sorted(set(category_chunk_rows) | set(category_doc_rows))
    by_category = {
        category: {
            "chunk": _aggregate_metric_rows(category_chunk_rows.get(category, ()), cutoffs),
            "doc": _aggregate_metric_rows(category_doc_rows.get(category, ()), cutoffs),
        }
        for category in all_categories
    }

    return {
        "total_questions": len(runs),
        "k_values": list(cutoffs),
        "routing_counts": dict(sorted(routing_counts.items())),
        "reranker_fallback_count": len(reranker_fallback_queries),
        "reranker_fallback_queries": reranker_fallback_queries,
        "graph_diagnostics": {
            "graph_hit_queries": graph_hit_queries,
            "total_graph_source_chunks": total_graph_source_chunks,
            "graph_chunks_in_top_k": total_graph_chunks_in_top_k,
        },
        "chunk": _aggregate_metric_rows(chunk_rows, cutoffs),
        "doc": _aggregate_metric_rows(doc_rows, cutoffs),
        "by_category": by_category,
        "per_query": per_query,
    }


def _render_metric_table(title: str, summary: Mapping[str, Any], k_values: Sequence[int]) -> list[str]:
    count = int(summary.get("evaluated_queries") or 0)
    if count == 0:
        return [f"=== {title} (chua co nhan ground-truth) ==="]
    metrics_by_k = summary["metrics_by_k"]
    lines = [
        f"=== {title} ({count} cau hoi) ===",
        f"{'K':<6} {'Hit@K':>10} {'Recall@K':>10} {'Prec@K':>10} {'MRR@K':>10} {'NDCG@K':>10}",
    ]
    for k in k_values:
        row = metrics_by_k[str(k)]
        lines.append(
            f"@{k:<5} "
            f"{row['hit_rate'] * 100:>9.1f}% "
            f"{row['recall'] * 100:>9.1f}% "
            f"{row['precision'] * 100:>9.1f}% "
            f"{row['mrr']:>10.4f} "
            f"{row['ndcg']:>10.4f}"
        )
    return lines


def format_evaluation_report(report: Mapping[str, Any]) -> str:
    """Format an evaluation report dictionary into a readable console table."""
    k_values = report["k_values"]
    lines: list[str] = []
    config = report.get("config")
    if isinstance(config, Mapping):
        lines.append("=== CAU HINH DANH GIA RETRIEVAL ===")
        lines.append(
            f"Merchant: {config.get('merchant_id', '-')} | "
            f"Dataset: {config.get('dataset', '-')} | "
            f"K: {','.join(str(k) for k in k_values)}"
        )
        max_per_doc = config.get("max_chunks_per_doc")
        cap_note = f" | max_per_doc={max_per_doc}" if max_per_doc is not None else ""
        fusion_note = (
            f" | graph_fusion={'ON' if config.get('graph_chunk_fusion') else 'OFF'}"
            if config.get("graph_rag")
            else ""
        )
        lines.append(
            f"Embedding: {config.get('embedding_model', '-')} | "
            f"classify={'ON' if config.get('query_classification') else 'OFF'} | "
            f"reranker={'ON' if config.get('reranker') else 'OFF'} | "
            f"hyde={'ON' if config.get('hyde') else 'OFF'} | "
            f"rewrite={'ON' if config.get('query_rewriting') else 'OFF'} | "
            f"graph_rag={'ON' if config.get('graph_rag') else 'OFF'}{fusion_note}{cap_note}"
        )
        routing_counts = report.get("routing_counts")
        if isinstance(routing_counts, Mapping) and routing_counts:
            routing_summary = ", ".join(
                f"{label}={count}" for label, count in routing_counts.items()
            )
            lines.append(f"Routing (status_worthy): {routing_summary}")
        graph_diag = report.get("graph_diagnostics")
        if isinstance(graph_diag, Mapping) and int(graph_diag.get("graph_hit_queries") or 0) > 0:
            lines.append(
                f"Graph diagnostics: hits={graph_diag['graph_hit_queries']}/{report.get('total_questions', 0)} | "
                f"source_chunks={graph_diag['total_graph_source_chunks']} | "
                f"in_top_k={graph_diag['graph_chunks_in_top_k']}"
            )
        lines.append("")

    lines.extend(_render_metric_table("CHUNK-LEVEL METRICS", report["chunk"], k_values))
    lines.append("")
    lines.extend(_render_metric_table("DOCUMENT-LEVEL METRICS", report["doc"], k_values))

    fallback_count = int(report.get("reranker_fallback_count") or 0)
    if fallback_count > 0:
        fallback_ids = ", ".join(report.get("reranker_fallback_queries") or ())
        lines.append("")
        lines.append(
            f"CANH BAO: {fallback_count}/{report.get('total_questions', 0)} cau bi reranker "
            f"fallback ve RRF ({fallback_ids}). Kiem tra RETRIEVAL_RERANKER_TIMEOUT_SECONDS."
        )

    max_k = k_values[-1]
    missed_chunks = [
        item for item in report.get("per_query", ()) if item.get("chunk_hit_at_max_k") is False
    ]
    if missed_chunks:
        lines.append("")
        lines.append(f"=== CAU HOI TRUOT CHUNK@{max_k} ({len(missed_chunks)}) ===")
        for item in missed_chunks[:10]:
            expected = ", ".join(item.get("missed_expected_chunks") or ())
            doc_note = "doc HIT" if item.get("doc_hit_at_max_k") else "doc MISS"
            lines.append(f"  - {item['question_id']} [{doc_note}]: thieu [{expected}]")

    return "\n".join(lines)
