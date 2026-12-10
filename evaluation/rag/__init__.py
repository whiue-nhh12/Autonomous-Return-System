"""Dataset loading, deterministic retrieval metrics, and end-to-end answer evaluation."""

from evaluation.rag.dataset import ChunkRef, EvalQuestion, load_eval_dataset
from evaluation.rag.metrics import (
    DEFAULT_K_VALUES,
    compute_ranking_metrics,
    evaluate_retrieval,
    format_evaluation_report,
)

__all__ = [
    "DEFAULT_K_VALUES",
    "ChunkRef",
    "EvalQuestion",
    "compute_ranking_metrics",
    "evaluate_retrieval",
    "format_evaluation_report",
    "load_eval_dataset",
]
