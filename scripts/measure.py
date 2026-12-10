"""Benchmark the RAG query pipeline with accurate cold/warm phase breakdowns.

By default, sys.setprofile is disabled so reported timings reflect real runtime
latency rather than profiler overhead. Use --profile-functions only when you
want a separate function-level Python profile pass.

Examples:
    python -m scripts.measure --merchant-id shopviet_default
    python -m scripts.measure --merchant-id shopviet_default --runs 5 --skip-generation
    python -m scripts.measure --merchant-id shopviet_default --questions-file data/sample_questions.json --max-questions 10 --skip-generation
    python -m scripts.measure --merchant-id shopviet_default --profile-functions --top 30
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, local, setprofile
from time import perf_counter
from types import CodeType, FrameType
from typing import Any

from observability.config import configure_logging
from rag.retrieval.config import get_retrieval_settings
from scripts.query import QueryRuntime, apply_reranker_override, load_retrieval_models

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_QUERY = (
    "Tôi mua tai nghe bluetooth bị lỗi do nhà sản xuất ở ngày thứ 12 sau khi nhận hàng. "
    "Theo quy định, tôi sẽ được xử lý đổi trả thế nào?"
)

_STARTUP_LABELS: tuple[tuple[str, str], ...] = (
    ("load_embedding_model", "Nạp embedding model (bge-m3)"),
    ("load_reranker", "Nạp reranker model"),
    ("settings_and_aliases", "Đọc cấu hình & aliases"),
    ("init_llm", "Khởi tạo LLM client"),
    ("connect_postgres", "Khởi tạo PostgreSQL pool"),
    ("connect_qdrant", "Khởi tạo Qdrant client"),
    ("connect_neo4j", "Khởi tạo Neo4j driver"),
    ("connect_elasticsearch", "Kết nối & kiểm tra Elasticsearch"),
    ("build_pipeline", "Lắp ghép RetrievalPipeline"),
)

# Ordered rows for the request overview table: (key, label, is_parallel_or_subitem)
_PHASE_ROWS: tuple[tuple[str, str, bool], ...] = (
    ("query_preparation", "Chuẩn bị query", False),
    ("query.classification", "  - Phân loại query", True),
    ("query.tokenization", "  - Tách token BM25", True),
    ("retrieval", "Truy xuất / tìm kiếm (tổng)", False),
    ("manifest.load_published_versions", "  - Đọc phiên bản publish (Postgres)", True),
    ("query_rewrite", "  - Query rewrite (LLM)", True),
    ("embedding.query", "  - Embedding query", True),
    ("search.hybrid_wall", "  - Hybrid search (wall-time)", True),
    ("search.keyword", "      * Elasticsearch keyword [song song]", True),
    ("search.vector", "      * Qdrant vector [song song]", True),
    ("search.hybrid_fusion", "      * RRF fusion", True),
    ("hyde_total", "  - HyDE (generate + embed + vector)", True),
    ("reranker", "  - Reranker", True),
    ("graph_total", "  - GraphRAG (extract + Neo4j)", True),
    ("graph.query_extraction", "      * Graph query extraction (LLM)", True),
    ("graph.neo4j_query", "      * Neo4j query", True),
    ("context_building", "Dựng context", False),
    ("answer_generation", "Sinh câu trả lời (LLM)", False),
    ("total", "TỔNG REQUEST (Input -> Output)", False),
)

# Non-overlapping sequential leaf phases used for top-bottleneck diagnosis.
_BOTTLENECK_PHASES: tuple[tuple[str, str], ...] = (
    ("query_preparation", "Chuẩn bị query (classify + tokenize)"),
    ("manifest.load_published_versions", "Đọc phiên bản publish (Postgres)"),
    ("query_rewrite", "Query rewrite (LLM)"),
    ("embedding.query", "Embedding query"),
    ("search.hybrid_wall", "Hybrid search (ES + Qdrant song song)"),
    ("hyde_total", "HyDE"),
    ("reranker", "Reranker"),
    ("graph_total", "GraphRAG (extract + Neo4j)"),
    ("context_building", "Dựng context"),
    ("answer_generation", "Sinh câu trả lời (LLM)"),
)


@dataclass(frozen=True)
class BenchmarkQuestion:
    question_id: str
    question: str
    source_doc: str | None = None
    category: str | None = None


@dataclass
class FunctionTiming:
    calls: int = 0
    self_seconds: float = 0.0
    cumulative_seconds: float = 0.0


class FunctionProfiler:
    """Collect inclusive and exclusive Python function time across threads."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.timings: dict[CodeType, FunctionTiming] = defaultdict(FunctionTiming)
        self._thread_state = local()
        self._lock = Lock()
        self._project_code_cache: dict[CodeType, bool] = {}

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        del arg
        if event == "call":
            if not self._is_project_code(frame.f_code):
                return
            stack = getattr(self._thread_state, "stack", None)
            if stack is None:
                stack = []
                self._thread_state.stack = stack
            stack.append((frame.f_code, perf_counter(), 0.0))
            return

        if event != "return":
            return

        stack = getattr(self._thread_state, "stack", None)
        if not stack or stack[-1][0] is not frame.f_code:
            return

        code, started_at, child_seconds = stack.pop()
        elapsed = perf_counter() - started_at
        self_seconds = max(0.0, elapsed - child_seconds)
        if stack:
            parent_code, parent_started, parent_child_seconds = stack[-1]
            stack[-1] = (parent_code, parent_started, parent_child_seconds + elapsed)

        with self._lock:
            timing = self.timings[code]
            timing.calls += 1
            timing.self_seconds += self_seconds
            timing.cumulative_seconds += elapsed

    def _is_project_code(self, code: CodeType) -> bool:
        cached = self._project_code_cache.get(code)
        if cached is not None:
            return cached

        try:
            path = Path(code.co_filename).resolve()
            relative_path = path.relative_to(self.project_root)
        except (OSError, ValueError):
            is_project_code = False
        else:
            is_project_code = (
                path.suffix == ".py"
                and relative_path.as_posix() != "scripts/measure.py"
            )
        with self._lock:
            return self._project_code_cache.setdefault(code, is_project_code)


def load_questions(questions_file: Path, *, max_questions: int = 0) -> list[BenchmarkQuestion]:
    """Load benchmark questions from a JSON array (compatible with data/sample_questions.json)."""
    resolved = questions_file.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Questions file does not exist: {resolved}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in questions file {resolved}: {exc}") from exc
    if not isinstance(payload, list):
        raise TypeError(f"Questions file {resolved} must contain a JSON array")

    questions: list[BenchmarkQuestion] = []
    for index, item in enumerate(payload, start=1):
        if isinstance(item, str) and item.strip():
            questions.append(BenchmarkQuestion(question_id=f"Q{index:02d}", question=item.strip()))
            continue
        if not isinstance(item, dict):
            raise TypeError(f"Question entry #{index} in {resolved} must be a string or object")
        text = item.get("question")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Question entry #{index} in {resolved} is missing a non-empty 'question'")
        question_id = str(item.get("id") or f"Q{index:02d}")
        raw_source = item.get("source_doc")
        source_doc = str(raw_source).strip() if isinstance(raw_source, str) and raw_source.strip() else None
        raw_category = item.get("category")
        category = str(raw_category).strip() if isinstance(raw_category, str) and raw_category.strip() else None
        questions.append(
            BenchmarkQuestion(
                question_id=question_id,
                question=text.strip(),
                source_doc=source_doc,
                category=category,
            )
        )
    if not questions:
        raise ValueError(f"Questions file {resolved} contains no questions")
    if max_questions > 0:
        return questions[:max_questions]
    return questions


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a non-empty numeric sequence."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * weight


def summarize_series(values: Sequence[float]) -> dict[str, float]:
    """Summarize a timing series in milliseconds."""
    if not values:
        return {"avg": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    nums = [float(v) for v in values]
    return {
        "avg": round(sum(nums) / len(nums), 2),
        "p50": round(percentile(nums, 50), 2),
        "p95": round(percentile(nums, 95), 2),
        "min": round(min(nums), 2),
        "max": round(max(nums), 2),
    }


def extract_phase_timings(run_result: dict[str, Any]) -> dict[str, float]:
    """Flatten stage and retrieval timings into one comparable phase map."""
    stages = run_result.get("timings_ms") or {}
    retrieval = run_result.get("retrieval_timings_ms") or {}
    phases: dict[str, float] = {}
    for key in ("query_preparation", "retrieval", "context_building", "answer_generation", "total"):
        if key in stages:
            phases[key] = round(float(stages[key]), 2)
    for key, value in retrieval.items():
        phases[key] = round(float(value), 2)

    hyde_parts = [
        float(retrieval[part])
        for part in ("hyde.generate_document", "embedding.hyde", "hyde.vector_search")
        if part in retrieval
    ]
    if hyde_parts:
        phases["hyde_total"] = round(sum(hyde_parts), 2)

    graph_parts = [
        float(retrieval[part])
        for part in ("graph.query_extraction", "graph.neo4j_query")
        if part in retrieval
    ]
    if graph_parts:
        phases["graph_total"] = round(sum(graph_parts), 2)
    return phases


def diagnose_bottlenecks(
    cold_phases: dict[str, float],
    warm_summary: dict[str, dict[str, float]],
) -> list[str]:
    """Identify the dominant latency phases and concrete optimization hints."""
    use_warm = bool(warm_summary)
    reference = {key: stats["avg"] for key, stats in warm_summary.items()} if use_warm else cold_phases
    total_ms = reference.get("total", 0.0)
    mode_label = "Warm avg" if use_warm else "Cold"
    findings: list[str] = []

    if total_ms > 0:
        ranked = sorted(
            (
                (reference[key], label)
                for key, label in _BOTTLENECK_PHASES
                if key in reference and reference[key] > 0
            ),
            key=lambda item: item[0],
            reverse=True,
        )[:3]
        if ranked:
            top_parts = [
                f"{label}: {ms:,.1f} ms ({(ms / total_ms) * 100:.1f}%)"
                for ms, label in ranked
            ]
            findings.append(f"Top pha tốn thời gian ({mode_label}): " + " | ".join(top_parts))

    es_ms = reference.get("search.keyword", 0.0)
    qdrant_ms = reference.get("search.vector", 0.0)
    if es_ms > 0 and qdrant_ms > 0:
        if es_ms >= qdrant_ms * 1.5:
            findings.append(
                f"Elasticsearch ({es_ms:,.1f} ms) chậm hơn Qdrant ({qdrant_ms:,.1f} ms) "
                f"{es_ms / qdrant_ms:.1f}x và đang quyết định toàn bộ Hybrid wall-time."
            )
        elif qdrant_ms >= es_ms * 1.5:
            findings.append(
                f"Qdrant ({qdrant_ms:,.1f} ms) chậm hơn Elasticsearch ({es_ms:,.1f} ms) "
                f"{qdrant_ms / es_ms:.1f}x và đang quyết định toàn bộ Hybrid wall-time."
            )

    embed_ms = reference.get("embedding.query", 0.0)
    if embed_ms >= 30.0 and es_ms >= 30.0:
        overlap_saving = min(embed_ms, es_ms)
        findings.append(
            f"Embedding query ({embed_ms:,.1f} ms) đang chạy tuần tự trước Elasticsearch ({es_ms:,.1f} ms); "
            f"chạy song song 2 bước này có thể giảm ~{overlap_saving:,.1f} ms."
        )

    manifest_ms = reference.get("manifest.load_published_versions", 0.0)
    if manifest_ms >= 50.0:
        findings.append(
            f"Đọc phiên bản publish từ Postgres mất {manifest_ms:,.1f} ms; "
            "cân nhắc cache TTL ngắn theo merchant_id hoặc warm connection pool."
        )

    cold_total = cold_phases.get("total", 0.0)
    warm_total = warm_summary.get("total", {}).get("avg", 0.0)
    if cold_total > 0 and warm_total > 0 and cold_total >= warm_total * 2.0:
        findings.append(
            f"Lượt đầu (Cold: {cold_total:,.1f} ms) chậm hơn trạng thái Warm ({warm_total:,.1f} ms) "
            f"{cold_total / warm_total:.1f}x — nên chạy 1 câu warmup khi khởi động backend."
        )

    return findings


def evaluate_retrieval_quality(
    runs: Sequence[tuple[BenchmarkQuestion, dict[str, Any]]],
    doc_source_names: dict[str, str],
) -> dict[str, Any]:
    """Summarize retrieval counts, routing, top scores, and optional Doc Hit@K."""
    rag_counts: list[int] = []
    graph_counts: list[int] = []
    scores: list[float] = []
    routing_counts: dict[str, int] = defaultdict(int)
    evaluated_hits = 0
    matched_hits = 0
    sample_sources: list[str] = []

    for index, (question, result) in enumerate(runs):
        output = result.get("output") or {}
        rag_docs = output.get("rag_documents") or []
        graph_docs = output.get("graph_documents") or []
        rag_counts.append(len(rag_docs))
        graph_counts.append(len(graph_docs))
        scores.append(float(output.get("score") or 0.0))

        routes = (result.get("input") or {}).get("status_worthy") or ["Normal"]
        for route in routes:
            routing_counts[str(route)] += 1

        resolved_names = [
            Path(doc_source_names.get(doc.get("doc_id", ""), doc.get("doc_id", ""))).name
            for doc in rag_docs
        ]
        if index == 0:
            sample_sources = list(dict.fromkeys(name for name in resolved_names if name))

        if question.source_doc:
            evaluated_hits += 1
            expected = Path(question.source_doc).name.casefold()
            if any(name.casefold() == expected for name in resolved_names):
                matched_hits += 1

    quality: dict[str, Any] = {
        "evaluated_queries": len(runs),
        "avg_rag_hits": round(sum(rag_counts) / len(rag_counts), 2) if rag_counts else 0.0,
        "avg_graph_hits": round(sum(graph_counts) / len(graph_counts), 2) if graph_counts else 0.0,
        "avg_top_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
        "routing_counts": dict(routing_counts),
        "sample_top_sources": sample_sources,
    }
    if evaluated_hits > 0:
        quality["doc_hit_at_k"] = {
            "matched": matched_hits,
            "total": evaluated_hits,
            "rate_pct": round((matched_hits / evaluated_hits) * 100, 1),
        }
    return quality


def build_report(
    *,
    config: dict[str, Any],
    startup_timings_ms: dict[str, float],
    cold_entry: tuple[BenchmarkQuestion, dict[str, Any]],
    warm_entries: Sequence[tuple[BenchmarkQuestion, dict[str, Any]]],
    doc_source_names: dict[str, str],
    multi_question_mode: bool,
) -> dict[str, Any]:
    """Assemble a single structured report shared by console rendering and --json output."""
    cold_phases = extract_phase_timings(cold_entry[1])
    warm_phase_lists: dict[str, list[float]] = defaultdict(list)
    for _, run_result in warm_entries:
        for key, value in extract_phase_timings(run_result).items():
            warm_phase_lists[key].append(value)
    warm_summary = {key: summarize_series(values) for key, values in warm_phase_lists.items()}

    all_entries = [cold_entry, *warm_entries]
    quality_entries = all_entries if multi_question_mode else [cold_entry]
    quality = evaluate_retrieval_quality(quality_entries, doc_source_names)
    bottlenecks = diagnose_bottlenecks(cold_phases, warm_summary)

    return {
        "config": config,
        "mode": "multi_question" if multi_question_mode else "single_query",
        "counts": {
            "cold_runs": 1,
            "warm_runs": len(warm_entries),
            "unique_questions": len({q.question for q, _ in all_entries}),
        },
        "startup_timings_ms": startup_timings_ms,
        "cold_timings_ms": cold_phases,
        "warm_timings_ms": warm_summary,
        "bottlenecks": bottlenecks,
        "quality": quality,
        "sample_query": cold_entry[0].question,
    }


def _percent_bar(pct: float, width: int = 16) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = round((clamped / 100.0) * width)
    return "[" + ("#" * filled) + ("." * (width - filled)) + "]"


def _format_ms(seconds: float) -> str:
    return f"{seconds * 1000:,.2f}"


def render_report(report: dict[str, Any]) -> str:
    """Format the 4-section performance overview (without function profiler)."""
    lines: list[str] = []
    config = report["config"]
    counts = report["counts"]
    startup = report["startup_timings_ms"]
    cold = report["cold_timings_ms"]
    warm = report["warm_timings_ms"]
    quality = report["quality"]

    lines.append("=== 1. CẤU HÌNH ĐANG ĐO ===")
    lines.append(
        f"Merchant: {config['merchant_id']} | Limit: {config['limit']} | "
        f"Mode: {report['mode']} ({counts['cold_runs']} cold + {counts['warm_runs']} warm, "
        f"{counts['unique_questions']} câu hỏi)"
    )
    lines.append(
        f"Embedding: {config['embedding_model']} | "
        f"LLM: {config['llm_provider']}/{config['llm_model']} "
        f"({'ON' if config['answer_generation'] else 'SKIPPED'})"
    )
    flags = [
        f"classify={'ON' if config['query_classification'] else 'OFF'}",
        f"rewrite={'ON' if config['query_rewriting'] else 'OFF'}",
        f"hyde={'ON' if config['hyde'] else 'OFF'}",
        f"reranker={'ON' if config['reranker'] else 'OFF'}",
        f"graph_rag={'ON' if config['graph_rag'] else 'OFF'}",
    ]
    lines.append("Tính năng: " + " | ".join(flags))
    lines.append(f"Câu mẫu: {report['sample_query']}")

    lines.append("\n=== 2. CHI PHÍ KHỞI ĐỘNG 1 LẦN (Tách riêng khỏi latency request) ===")
    for key, label in _STARTUP_LABELS:
        if key in startup:
            lines.append(f"  {label:<38} {startup[key]:>10,.2f} ms")
    if "total" in startup:
        lines.append(f"  {'TỔNG KHỞI ĐỘNG':<38} {startup['total']:>10,.2f} ms")

    has_warm = bool(warm)
    ref_total = warm.get("total", {}).get("avg", 0.0) if has_warm else cold.get("total", 0.0)
    lines.append("\n=== 3. TỔNG QUAN REQUEST (Cold vs Warm & % Tỷ trọng) ===")
    if has_warm:
        lines.append(
            f"{'Công đoạn':<42} {'Cold (ms)':>10} {'Warm avg':>10} "
            f"{'Warm p50':>10} {'Warm p95':>10} {'%':>6}  Phân bổ"
        )
    else:
        lines.append(f"{'Công đoạn':<42} {'Cold (ms)':>10} {'%':>6}  Phân bổ")

    for key, label, _ in _PHASE_ROWS:
        if key not in cold and key not in warm:
            continue
        cold_val = cold.get(key, 0.0)
        if has_warm:
            stats = warm.get(key, {"avg": 0.0, "p50": 0.0, "p95": 0.0})
            pct = (stats["avg"] / ref_total * 100.0) if ref_total > 0 else 0.0
            lines.append(
                f"{label:<42} {cold_val:>10,.2f} {stats['avg']:>10,.2f} "
                f"{stats['p50']:>10,.2f} {stats['p95']:>10,.2f} {pct:>5.1f}%  {_percent_bar(pct)}"
            )
        else:
            pct = (cold_val / ref_total * 100.0) if ref_total > 0 else 0.0
            lines.append(f"{label:<42} {cold_val:>10,.2f} {pct:>5.1f}%  {_percent_bar(pct)}")

    lines.append(
        "Lưu ý: Các dòng thụt lề là thành phần con của pha phía trên; "
        "Elasticsearch và Qdrant chạy song song nên thời gian chồng lấp."
    )

    lines.append("\n=== 4. CHẨN ĐOÁN ĐIỂM NGHẼN & TÍN HIỆU KẾT QUẢ ===")
    for item in report["bottlenecks"]:
        lines.append(f"  - {item}")
    routing_text = ", ".join(f"{name}={cnt}" for name, cnt in quality["routing_counts"].items())
    lines.append(
        f"  - Kết quả truy xuất: avg RAG={quality['avg_rag_hits']:.1f}, "
        f"avg Graph={quality['avg_graph_hits']:.1f}, "
        f"avg top_score={quality['avg_top_score']:.4f}, routing=[{routing_text}]"
    )
    if quality["sample_top_sources"]:
        lines.append("  - Top tài liệu mẫu: " + ", ".join(quality["sample_top_sources"][:5]))
    if "doc_hit_at_k" in quality:
        hit = quality["doc_hit_at_k"]
        lines.append(
            f"  - Doc Hit@{config['limit']} (theo source_doc): "
            f"{hit['matched']}/{hit['total']} ({hit['rate_pct']:.1f}%)"
        )
    return "\n".join(lines)


def _render_function_profile(profile: FunctionProfiler, top: int) -> str:
    lines: list[str] = [
        "\n=== 5. PROFILING HÀM PYTHON (--profile-functions, có overhead profiler) ==="
    ]
    module_self_seconds: dict[str, float] = defaultdict(float)
    for code, timing in profile.timings.items():
        path = Path(code.co_filename).resolve()
        try:
            module = path.relative_to(_PROJECT_ROOT).with_suffix("").as_posix().replace("/", ".")
        except ValueError:
            continue
        module_self_seconds[module] += timing.self_seconds

    lines.append(f"{'Module':<58} {'Self time (ms)':>16}")
    for module, seconds in sorted(module_self_seconds.items(), key=lambda item: item[1], reverse=True):
        lines.append(f"{module:<58} {_format_ms(seconds):>16}")

    entries = sorted(
        profile.timings.items(),
        key=lambda item: item[1].cumulative_seconds,
        reverse=True,
    )
    if top:
        entries = entries[:top]

    lines.append(f"\n{'Calls':>8} {'Self (ms)':>14} {'Cumulative (ms)':>18}  Function")
    for code, timing in entries:
        try:
            filename = Path(code.co_filename).resolve().relative_to(_PROJECT_ROOT).as_posix()
        except ValueError:
            filename = code.co_filename
        location = f"{filename}:{code.co_firstlineno} - {code.co_name}"
        lines.append(
            f"{timing.calls:>8} "
            f"{_format_ms(timing.self_seconds):>14} "
            f"{_format_ms(timing.cumulative_seconds):>18}  "
            f"{location}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure real cold/warm RAG query performance and highlight bottlenecks."
    )
    parser.add_argument("query", nargs="?", help="Question to send to the retrieval system")
    parser.add_argument("--merchant-id", required=True, help="Trusted merchant scope for this query")
    parser.add_argument("--limit", type=int, default=5, help="Maximum number of results per retrieval source")
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of warm runs after 1 cold run in single-query mode (default: 3; 0 for cold only)",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Skip LLM answer generation to benchmark pure retrieval quickly",
    )
    parser.add_argument(
        "--questions-file",
        type=Path,
        help="Optional JSON file of benchmark questions (e.g. data/sample_questions.json)",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=0,
        help="Maximum questions to load from --questions-file (0 loads all)",
    )
    parser.add_argument(
        "--profile-functions",
        action="store_true",
        help="Run a separate sys.setprofile pass after timing measurements for Python function details",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=30,
        help="Maximum Python functions to show when --profile-functions is enabled (0 shows all)",
    )
    parser.add_argument(
        "--reranker",
        choices=("on", "off"),
        default=None,
        help="Enable or disable cross-encoder reranking (overrides RETRIEVAL_ENABLE_RERANKER)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output the complete benchmark report as JSON",
    )
    return parser


def _load_models(retrieval_settings):
    return load_retrieval_models(retrieval_settings)


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="backslashreplace")

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit <= 0:
        parser.error("--limit must be greater than zero")
    if args.runs < 0:
        parser.error("--runs cannot be negative")
    if args.max_questions < 0:
        parser.error("--max-questions cannot be negative")
    if args.top < 0:
        parser.error("--top cannot be negative")

    try:
        if args.questions_file is not None:
            questions = load_questions(args.questions_file, max_questions=args.max_questions)
            multi_question_mode = len(questions) > 1
        else:
            query_text = args.query if args.query is not None else _DEFAULT_QUERY
            questions = [BenchmarkQuestion(question_id="Q01", question=query_text)]
            multi_question_mode = False
    except (FileNotFoundError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    startup_wall_start = perf_counter()
    try:
        if not args.json:
            print("Đang nạp model và khởi tạo kết nối...", file=sys.stderr)
        retrieval_settings = apply_reranker_override(get_retrieval_settings(), args.reranker)
        query_encoder, reranker, model_timings = _load_models(retrieval_settings)
    except Exception as exc:  # noqa: BLE001
        print(f"Model initialization failed: {exc}", file=sys.stderr)
        return 1

    profiler: FunctionProfiler | None = None
    try:
        with QueryRuntime(
            query_encoder=query_encoder,
            reranker=reranker,
            retrieval_settings=retrieval_settings,
        ) as runtime:
            startup_timings_ms = {
                **model_timings,
                **runtime.startup_timings_ms,
                "total": round((perf_counter() - startup_wall_start) * 1000, 2),
            }
            doc_source_names = runtime.get_doc_source_names(args.merchant_id)
            config = runtime.config_snapshot(
                merchant_id=args.merchant_id,
                limit=args.limit,
                skip_generation=args.skip_generation,
            )

            cold_question = questions[0]
            cold_result = runtime.execute(
                cold_question.question,
                merchant_id=args.merchant_id,
                limit=args.limit,
                skip_generation=args.skip_generation,
            )
            cold_entry = (cold_question, cold_result)

            warm_entries: list[tuple[BenchmarkQuestion, dict[str, Any]]] = []
            if multi_question_mode:
                for question in questions[1:]:
                    warm_result = runtime.execute(
                        question.question,
                        merchant_id=args.merchant_id,
                        limit=args.limit,
                        skip_generation=args.skip_generation,
                    )
                    warm_entries.append((question, warm_result))
            else:
                for _ in range(args.runs):
                    warm_result = runtime.execute(
                        cold_question.question,
                        merchant_id=args.merchant_id,
                        limit=args.limit,
                        skip_generation=args.skip_generation,
                    )
                    warm_entries.append((cold_question, warm_result))

            if args.profile_functions:
                profiler = FunctionProfiler(_PROJECT_ROOT)
                sys.setprofile(profiler)
                setprofile(profiler)
                try:
                    runtime.execute(
                        cold_question.question,
                        merchant_id=args.merchant_id,
                        limit=args.limit,
                        skip_generation=args.skip_generation,
                    )
                finally:
                    sys.setprofile(None)
                    setprofile(None)
    except Exception as exc:  # noqa: BLE001
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1

    report = build_report(
        config=config,
        startup_timings_ms=startup_timings_ms,
        cold_entry=cold_entry,
        warm_entries=warm_entries,
        doc_source_names=doc_source_names,
        multi_question_mode=multi_question_mode,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    print(render_report(report))
    if profiler is not None:
        print(_render_function_profile(profiler, args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
