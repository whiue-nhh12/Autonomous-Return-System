"""Run deterministic RAG retrieval evaluation (Hit@K, Recall@K, Precision@K, MRR@K, NDCG@K).

Examples:
    python -m evaluation.rag.runner --merchant-id shopviet_default
    python -m evaluation.rag.runner --merchant-id shopviet_default --dataset evaluation/rag/golden_dataset.json --k 1,3,5,10
    python -m evaluation.rag.runner --merchant-id shopviet_default --reranker on --disable-llm-augmentations
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evaluation.rag.dataset import EvalQuestion, load_eval_dataset
from evaluation.rag.metrics import (
    DEFAULT_K_VALUES,
    evaluate_retrieval,
    format_evaluation_report,
    normalize_k_values,
)
from observability.config import configure_logging
from rag.retrieval.config import RetrievalSettings, get_retrieval_settings
from scripts.query import QueryRuntime, load_retrieval_models


def parse_k_list(raw: str) -> tuple[int, ...]:
    """Parse comma-separated cutoff values such as '1,3,5,10'."""
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("--k must contain at least one positive integer")
    try:
        values = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"Invalid --k list {raw!r}: all cutoffs must be integers") from exc
    return normalize_k_values(values)


def resolve_eval_settings(
    base_settings: RetrievalSettings,
    *,
    reranker_override: str | None = None,
    disable_llm_augmentations: bool = False,
    max_chunks_per_doc: int | None = None,
    graph_fusion_override: str | None = None,
) -> RetrievalSettings:
    """Build an evaluation-scoped RetrievalSettings copy without mutating global cache."""
    updates: dict[str, Any] = {}
    if reranker_override == "on":
        updates["enable_reranker"] = True
    elif reranker_override == "off":
        updates["enable_reranker"] = False
    if graph_fusion_override == "on":
        updates["enable_graph_chunk_fusion"] = True
    elif graph_fusion_override == "off":
        updates["enable_graph_chunk_fusion"] = False
    if disable_llm_augmentations:
        updates.update(
            {
                "enable_query_classification": False,
                "enable_query_rewriting": False,
                "enable_hyde": False,
            }
        )
    if max_chunks_per_doc is not None:
        if max_chunks_per_doc < 0:
            raise ValueError("--max-chunks-per-doc cannot be negative")
        updates["max_chunks_per_doc"] = None if max_chunks_per_doc == 0 else max_chunks_per_doc
    if not updates:
        return base_settings
    return base_settings.model_copy(update=updates)


def run_evaluation(
    *,
    runtime: Any,
    questions: Sequence[EvalQuestion],
    merchant_id: str,
    dataset_label: str,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    skip_generation: bool = True,
) -> dict[str, Any]:
    """Execute queries through runtime and compute chunk/doc retrieval metrics."""
    cutoffs = normalize_k_values(k_values)
    max_k = cutoffs[-1]
    doc_source_names = runtime.get_doc_source_names(merchant_id)
    config = runtime.config_snapshot(
        merchant_id=merchant_id,
        limit=max_k,
        skip_generation=skip_generation,
    )
    config["dataset"] = dataset_label

    runs: list[tuple[EvalQuestion, dict[str, Any]]] = []
    for question in questions:
        result = runtime.execute(
            question.question,
            merchant_id=merchant_id,
            limit=max_k,
            skip_generation=skip_generation,
        )
        runs.append((question, result))

    report = evaluate_retrieval(
        runs,
        doc_source_names=doc_source_names,
        k_values=cutoffs,
        reranker_enabled=bool(config.get("reranker")),
    )
    report["config"] = config
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval quality (Hit@K, Recall@K, Precision@K, MRR@K, NDCG@K)."
    )
    parser.add_argument("--merchant-id", required=True, help="Trusted merchant scope to query")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/sample_questions.json"),
        help="Path to evaluation dataset JSON (default: data/sample_questions.json)",
    )
    parser.add_argument(
        "--k",
        default="1,3,5,10",
        help="Comma-separated K cutoffs to compute (default: 1,3,5,10)",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=0,
        help="Maximum questions to evaluate (0 evaluates all)",
    )
    parser.add_argument(
        "--reranker",
        choices=("on", "off"),
        help="Override RETRIEVAL_ENABLE_RERANKER for quick on/off comparison",
    )
    parser.add_argument(
        "--max-chunks-per-doc",
        type=int,
        help="Optional diversity cap per doc_id after reranking (0 disables cap)",
    )
    parser.add_argument(
        "--disable-llm-augmentations",
        action="store_true",
        help="Disable query classification, query rewriting, and HyDE for deterministic pure retrieval",
    )
    parser.add_argument(
        "--with-graph",
        action="store_true",
        help="Also connect Neo4j and run GraphRAG during evaluation (disabled by default)",
    )
    parser.add_argument(
        "--graph-fusion",
        choices=("on", "off"),
        help="Override RETRIEVAL_ENABLE_GRAPH_CHUNK_FUSION for clean A/B comparison",
    )
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="Also generate LLM answers (disabled by default for fast pure-retrieval eval)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the full JSON evaluation report",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full JSON report to stdout instead of the summary table",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="backslashreplace")

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        k_values = parse_k_list(args.k)
        questions = load_eval_dataset(args.dataset, max_questions=args.max_questions)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    try:
        if not args.json:
            print("Dang nap model va khoi tao pipeline danh gia retrieval...", file=sys.stderr)
        effective_settings = resolve_eval_settings(
            get_retrieval_settings(),
            reranker_override=args.reranker,
            disable_llm_augmentations=args.disable_llm_augmentations,
            max_chunks_per_doc=args.max_chunks_per_doc,
            graph_fusion_override=args.graph_fusion,
        )
        query_encoder, reranker, _ = load_retrieval_models(effective_settings)
        with QueryRuntime(
            query_encoder=query_encoder,
            reranker=reranker,
            enable_llm=args.with_generation,
            enable_graph=args.with_graph,
            retrieval_settings=effective_settings,
        ) as runtime:
            report = run_evaluation(
                runtime=runtime,
                questions=questions,
                merchant_id=args.merchant_id,
                dataset_label=args.dataset.as_posix(),
                k_values=k_values,
                skip_generation=not args.with_generation,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"Retrieval evaluation failed: {exc}", file=sys.stderr)
        return 1

    if args.output is not None:
        output_path = args.output.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_evaluation_report(report))
        if args.output is not None:
            print(f"\nDa luu bao cao JSON tai: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
