"""End-to-end answer evaluation for RAG + GraphRAG using LLM-as-a-Judge, bge-m3, and policy checks.

Examples:
    # Live end-to-end eval on the 30-question mini dataset (with GraphRAG)
    python -B -m evaluation.rag.answer_eval `
        --merchant-id shopviet_default `
        --dataset evaluation/rag/golden_dataset_mini.json `
        --reranker on --with-graph --max-chunks-per-doc 3 `
        --output evaluation/rag/report_answer_mini.json `
        --csv evaluation/rag/report_answer_mini.csv

    # Offline re-judge from a previously saved report without re-running retrieval/generation
    python -B -m evaluation.rag.answer_eval `
        --from-predictions evaluation/rag/report_answer_mini.json `
        --judge-provider groq --judge-model openai/gpt-oss-120b `
        --output evaluation/rag/report_answer_rejudged.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from time import sleep
from typing import Any

from dotenv import dotenv_values
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from evaluation.rag.dataset import EvalQuestion, load_eval_dataset
from evaluation.rag.metrics import evaluate_retrieval, normalize_k_values
from evaluation.rag.runner import parse_k_list, resolve_eval_settings
from rag.core.llm.text_generation import (
    GeminiTextGenerator,
    GroqTextGenerator,
    OpenAITextGenerator,
    TextGenerator,
)
from rag.retrieval.config import LLMProvider, get_retrieval_settings

_LOGGER = logging.getLogger(__name__)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]

_JUDGE_SCORE_KEYS = (
    "faithfulness",
    "answer_correctness",
    "answer_relevancy",
    "context_sufficiency",
)
_QUALITY_WEIGHTS = {
    "faithfulness": 0.35,
    "answer_correctness": 0.40,
    "answer_relevancy": 0.15,
    "semantic_similarity": 0.10,
}

_CITATION_GROUP_RE = re.compile(r"\[((?:RAG|GRAPH)-\d+(?:\s*,\s*(?:RAG|GRAPH)-\d+)*)\]")
_CITATION_TOKEN_RE = re.compile(r"(RAG|GRAPH)-(\d+)")
_STRIP_NON_POLICY_NUMBERS_RE = re.compile(
    r"\[(?:RAG|GRAPH)-\d+(?:\s*,\s*(?:RAG|GRAPH)-\d+)*\]"
    r"|\b(?:CS|ORD|RET|INV|SKU|TXN)-\d+\b"
    r"|\bv\d+\b"
    r"|(?:^|(?<=\n))\s*\d+\.\s+",
    re.IGNORECASE,
)
_SCALED_MONEY_RE = re.compile(
    r"(?<!\w)(\d+(?:[.,]\d+)?)\s*(trieu|triệu|tr|nghin|nghìn|ngan|ngàn|k)(?![a-zA-Z\u00C0-\u024F\u1E00-\u1EFF])",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(?<!\w)(\d+(?:[.,]\d+)?)\s*%")
_GROUPED_THOUSANDS_RE = re.compile(r"(?<!\w)(\d{1,3}(?:\.\d{3})+)(?!\w)")
_PLAIN_NUMBER_RE = re.compile(r"(?<!\w)(\d+(?:[.,]\d+)?)(?!\w)")
_RETRY_IN_RE = re.compile(
    r"try again in\s+((?:\d+(?:\.\d+)?\s*(?:ms|h|m|s)\s*)+)",
    re.IGNORECASE,
)
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", re.IGNORECASE)
_DURATION_MULTIPLIERS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
_REUSABLE_VERDICTS = frozenset({"PASS", "PARTIAL", "FAIL"})


class JudgeSettings(BaseSettings):
    """Environment-backed configuration for the independent LLM judge."""

    model_config = SettingsConfigDict(
        env_prefix="EVAL_JUDGE_",
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    provider: LLMProvider = "groq"
    model: str = "openai/gpt-oss-120b"
    api_key: SecretStr | None = None
    base_url: str | None = None
    max_tokens: int = Field(default=2048, gt=0)
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    retry_backoff_seconds: float = Field(default=2.0, gt=0)
    delay_seconds: float = Field(default=0.0, ge=0.0)


def create_judge_generator(
    settings: JudgeSettings,
    *,
    dotenv: Mapping[str, str | None] | None = None,
) -> TextGenerator:
    """Create a JSON-mode TextGenerator for the judge, separate from the answer generator."""
    env_map = dotenv if dotenv is not None else dotenv_values(_PROJECT_ROOT / ".env")
    fallback_env_by_provider = {
        "groq": ("RETRIEVAL_GRAPH_EXTRACTOR_API_KEY", "GROQ_API_KEY"),
        "genai": ("GEMINI_API_KEY", "RETRIEVAL_LLM_API_KEY"),
        "openai": ("OPENAI_API_KEY", "RETRIEVAL_LLM_API_KEY"),
    }
    api_key = settings.api_key.get_secret_value().strip() if settings.api_key else ""
    if not api_key:
        for env_name in fallback_env_by_provider[settings.provider]:
            candidate = (os.getenv(env_name) or env_map.get(env_name) or "").strip()
            if candidate:
                api_key = candidate
                break
    if not api_key:
        expected = ", ".join(fallback_env_by_provider[settings.provider])
        raise ValueError(
            f"Judge provider '{settings.provider}' requires EVAL_JUDGE_API_KEY (or {expected})"
        )

    base_url = settings.base_url or None
    if settings.provider == "openai":
        use_json_format = not (
            base_url is not None
            and "token-api.fpt.ai" in base_url.casefold()
            and "gpt-oss" in settings.model.casefold()
        )
        return OpenAITextGenerator(
            model=settings.model,
            api_key=api_key,
            base_url=base_url,
            response_format={"type": "json_object"} if use_json_format else None,
        )
    if settings.provider == "groq":
        return GroqTextGenerator(
            model=settings.model,
            api_key=api_key,
            base_url=base_url,
            timeout_seconds=settings.timeout_seconds,
            response_format={"type": "json_object"},
        )
    return GeminiTextGenerator(
        model=settings.model,
        api_key=api_key,
        base_url=base_url,
        timeout_seconds=settings.timeout_seconds,
        response_mime_type="application/json",
    )


def _format_canonical_float(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.4f}".rstrip("0").rstrip(".")


def extract_policy_numbers(text: str) -> set[str]:
    """Extract normalized policy numbers (currency, percentages, durations) while ignoring IDs and list markers."""
    if not text or not text.strip():
        return set()

    cleaned = _STRIP_NON_POLICY_NUMBERS_RE.sub(" ", text)
    found: set[str] = set()

    def _consume_scaled(match: re.Match[str]) -> str:
        raw_num = match.group(1).replace(",", ".")
        unit = match.group(2).lower()
        multiplier = 1_000_000 if unit in {"trieu", "triệu", "tr"} else 1_000
        try:
            found.add(_format_canonical_float(float(raw_num) * multiplier))
        except ValueError:
            pass
        return " "

    cleaned = _SCALED_MONEY_RE.sub(_consume_scaled, cleaned)

    def _consume_percent(match: re.Match[str]) -> str:
        raw_num = match.group(1).replace(",", ".")
        try:
            found.add(f"{_format_canonical_float(float(raw_num))}%")
        except ValueError:
            pass
        return " "

    cleaned = _PERCENT_RE.sub(_consume_percent, cleaned)

    def _consume_grouped(match: re.Match[str]) -> str:
        digits = match.group(1).replace(".", "")
        if digits.isdigit():
            found.add(str(int(digits)))
        return " "

    cleaned = _GROUPED_THOUSANDS_RE.sub(_consume_grouped, cleaned)

    for match in _PLAIN_NUMBER_RE.finditer(cleaned):
        raw = match.group(1).replace(",", ".")
        try:
            found.add(_format_canonical_float(float(raw)))
        except ValueError:
            continue
    return found


def compute_number_recall(answer: str, reference: str | None) -> dict[str, Any]:
    """Check what fraction of policy numbers in the reference answer appear in the generated answer."""
    expected = extract_policy_numbers(reference or "")
    if not expected:
        return {
            "number_recall": None,
            "expected_numbers": [],
            "missing_numbers": [],
        }
    actual = extract_policy_numbers(answer)
    missing = sorted(expected - actual)
    matched = len(expected) - len(missing)
    return {
        "number_recall": round(matched / len(expected), 4),
        "expected_numbers": sorted(expected),
        "missing_numbers": missing,
    }


def evaluate_citations(
    answer: str,
    *,
    rag_count: int,
    graph_count: int,
) -> dict[str, Any]:
    """Validate [RAG-n] and [GRAPH-n] citations against the actually retrieved source counts."""
    cited: list[str] = []
    invalid: list[str] = []
    for group_match in _CITATION_GROUP_RE.finditer(answer or ""):
        for token_match in _CITATION_TOKEN_RE.finditer(group_match.group(1)):
            kind = token_match.group(1)
            index = int(token_match.group(2))
            label = f"{kind}-{index}"
            if label not in cited:
                cited.append(label)
            max_allowed = rag_count if kind == "RAG" else graph_count
            if (index < 1 or index > max_allowed) and label not in invalid:
                invalid.append(label)

    has_sources = (rag_count + graph_count) > 0
    return {
        "citation_present": bool(cited),
        "citation_valid": (not invalid) if cited else (not has_sources),
        "cited_sources": cited,
        "invalid_citations": invalid,
    }


def compute_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity clamped to [0.0, 1.0]."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return round(max(0.0, min(1.0, dot / (norm_a * norm_b))), 4)


def build_context_entries(run_result: Mapping[str, Any]) -> list[str]:
    """Format both rag_documents and graph_documents into judge-readable context strings."""
    output = run_result.get("output") or {}
    entries: list[str] = []
    for index, doc in enumerate(output.get("rag_documents") or [], start=1):
        source = doc.get("source") or f"RAG-{index}"
        text = str(doc.get("text") or "").strip()
        if text:
            entries.append(f"[{source}] {text}")
    for index, graph_doc in enumerate(output.get("graph_documents") or [], start=1):
        source = graph_doc.get("source") or f"GRAPH-{index}"
        rule = graph_doc.get("rule")
        if isinstance(rule, Mapping):
            compact_rule = {
                k: v
                for k, v in rule.items()
                if v not in (None, "", [], {}) and k not in {"merchant_id", "embedding"}
            }
            payload: dict[str, Any] = {"rule": compact_rule}
            evidence = graph_doc.get("evidence")
            if evidence:
                payload["evidence"] = evidence
            compact = json.dumps(payload, ensure_ascii=False)
        else:
            compact = json.dumps(graph_doc, ensure_ascii=False)
        entries.append(f"[{source}] {compact}")
    return entries


def _build_judge_prompt(
    *,
    question: str,
    answer: str,
    reference: str | None,
    contexts: Sequence[str],
) -> str:
    joined_contexts = "\n\n".join(contexts)[:15_000] if contexts else "(Khong co context truy xuat)"
    reference_block = (reference or "").strip() or "(Khong co dap an mau)"
    return (
        "You are a strict auditor evaluating a Vietnamese return/refund policy QA assistant.\n"
        "Score the ASSISTANT_ANSWER against QUESTION, RETRIEVED_CONTEXTS, and REFERENCE_ANSWER.\n"
        "Pay special attention to: monetary thresholds (VND), time windows (days/hours/minutes), "
        "shipping fee responsibility, required evidence, exclusions, and policy version (v1 vs v2).\n\n"
        "Return ONLY one JSON object with these exact keys:\n"
        "{\n"
        '  "faithfulness": <float 0.0..1.0 - every factual claim in ASSISTANT_ANSWER is supported by RETRIEVED_CONTEXTS>,\n'
        '  "answer_correctness": <float 0.0..1.0 - factual and numerical agreement with REFERENCE_ANSWER; if REFERENCE_ANSWER is missing, score against RETRIEVED_CONTEXTS>,\n'
        '  "answer_relevancy": <float 0.0..1.0 - directly and completely answers all parts of QUESTION>,\n'
        '  "context_sufficiency": <float 0.0..1.0 - RETRIEVED_CONTEXTS contain enough facts to answer QUESTION>,\n'
        '  "verdict": <"PASS" | "PARTIAL" | "FAIL">,\n'
        '  "hallucinated_claims": <list of short strings for unsupported claims, or []>,\n'
        '  "missing_facts": <list of short strings for missing required points, or []>,\n'
        '  "numeric_or_policy_errors": <list of short strings for wrong numbers/fees/versions, or []>,\n'
        '  "rationale": <concise 1-2 sentence explanation in Vietnamese>\n'
        "}\n\n"
        "Grading rules:\n"
        "- If ASSISTANT_ANSWER invents a number, rule, or timeframe not in RETRIEVED_CONTEXTS, faithfulness <= 0.4.\n"
        "- If ASSISTANT_ANSWER has a wrong monetary threshold, timeframe, or shipping fee payer compared to REFERENCE_ANSWER, "
        "answer_correctness <= 0.5 and verdict cannot be PASS.\n"
        "- PASS requires answer_correctness >= 0.8 and faithfulness >= 0.8 with no numeric_or_policy_errors.\n\n"
        f"QUESTION:\n{question}\n\n"
        f"REFERENCE_ANSWER:\n{reference_block}\n\n"
        f"RETRIEVED_CONTEXTS:\n{joined_contexts}\n\n"
        f"ASSISTANT_ANSWER:\n{answer or '(Cau tra loi rong)'}\n"
    )


def parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Parse and validate a judge LLM JSON response, stripping optional markdown fences."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise TypeError("Judge output must be a JSON object")

    parsed: dict[str, Any] = {}
    for key in _JUDGE_SCORE_KEYS:
        raw_score = payload.get(key)
        if raw_score is None or isinstance(raw_score, bool):
            raise ValueError(f"Judge output missing numeric score '{key}'")
        score = max(0.0, min(1.0, float(raw_score)))
        parsed[key] = round(score, 4)

    raw_verdict = str(payload.get("verdict") or "").strip().upper()
    if raw_verdict not in {"PASS", "PARTIAL", "FAIL"}:
        if parsed["answer_correctness"] >= 0.8 and parsed["faithfulness"] >= 0.8:
            raw_verdict = "PASS"
        elif parsed["answer_correctness"] >= 0.5:
            raw_verdict = "PARTIAL"
        else:
            raw_verdict = "FAIL"
    parsed["verdict"] = raw_verdict

    for list_key in ("hallucinated_claims", "missing_facts", "numeric_or_policy_errors"):
        items = payload.get(list_key)
        if isinstance(items, list):
            parsed[list_key] = [str(item).strip() for item in items if str(item).strip()]
        else:
            parsed[list_key] = []
    parsed["rationale"] = str(payload.get("rationale") or "").strip()
    return parsed


def _parse_retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        raw_header = headers.get("retry-after") or headers.get("Retry-After")
        if raw_header is not None:
            try:
                parsed = float(str(raw_header).strip())
            except ValueError:
                parsed = None
            if parsed is not None and parsed > 0:
                return parsed

    match = _RETRY_IN_RE.search(str(exc))
    if not match:
        return None
    total = 0.0
    for amount, unit in _DURATION_PART_RE.findall(match.group(1)):
        total += float(amount) * _DURATION_MULTIPLIERS[unit.lower()]
    return total if total > 0 else None


def _is_daily_rate_limit(exc: Exception) -> bool:
    message = str(exc).casefold()
    return any(
        token in message
        for token in ("tokens per day", "(tpd)", "requests per day", "(rpd)")
    )


def judge_single_answer(
    judge_generator: TextGenerator,
    *,
    question: str,
    answer: str,
    reference: str | None,
    contexts: Sequence[str],
    max_tokens: int = 2048,
    timeout_seconds: float = 30.0,
    max_retries: int = 3,
    retry_backoff_seconds: float = 2.0,
    max_retry_wait_seconds: float = 60.0,
) -> dict[str, Any]:
    """Run LLM-as-a-Judge for one QA pair with retry/backoff on transient errors."""
    prompt = _build_judge_prompt(
        question=question,
        answer=answer,
        reference=reference,
        contexts=contexts,
    )
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            raw = judge_generator.generate(
                prompt,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
            )
            return parse_judge_json(raw)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if _is_daily_rate_limit(exc) or attempt >= max_retries:
                break
            retry_after = _parse_retry_after_seconds(exc)
            if retry_after is not None and retry_after > max_retry_wait_seconds:
                break
            backoff = retry_backoff_seconds * (2**attempt)
            wait_seconds = min(
                max_retry_wait_seconds,
                max(backoff, retry_after + 1.0) if retry_after is not None else backoff,
            )
            _LOGGER.warning(
                "Judge call failed on attempt %d/%d (%s); retrying in %.1fs",
                attempt + 1,
                max_retries + 1,
                type(exc).__name__,
                wait_seconds,
            )
            sleep(wait_seconds)
    raise RuntimeError(f"Judge failed after {max_retries + 1} attempts: {last_exc}") from last_exc


def _compute_quality_score(
    *,
    judge_scores: Mapping[str, Any] | None,
    semantic_similarity: float | None,
) -> float | None:
    weighted_sum = 0.0
    total_weight = 0.0
    if judge_scores:
        for key in ("faithfulness", "answer_correctness", "answer_relevancy"):
            value = judge_scores.get(key)
            if isinstance(value, (int, float)):
                weight = _QUALITY_WEIGHTS[key]
                weighted_sum += float(value) * weight
                total_weight += weight
    if semantic_similarity is not None:
        weight = _QUALITY_WEIGHTS["semantic_similarity"]
        weighted_sum += semantic_similarity * weight
        total_weight += weight
    if total_weight == 0.0:
        return None
    return round(weighted_sum / total_weight, 4)


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return round(sum(present) / len(present), 4)


def _aggregate_answer_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    if count == 0:
        return {"evaluated_queries": 0}

    verdicts: dict[str, int] = defaultdict(int)
    for row in rows:
        verdicts[str(row.get("verdict") or "UNJUDGED")] += 1

    return {
        "evaluated_queries": count,
        "faithfulness": _mean_or_none([row.get("faithfulness") for row in rows]),
        "answer_correctness": _mean_or_none([row.get("answer_correctness") for row in rows]),
        "answer_relevancy": _mean_or_none([row.get("answer_relevancy") for row in rows]),
        "context_sufficiency": _mean_or_none([row.get("context_sufficiency") for row in rows]),
        "semantic_similarity": _mean_or_none([row.get("semantic_similarity") for row in rows]),
        "number_recall": _mean_or_none([row.get("number_recall") for row in rows]),
        "answer_quality_score": _mean_or_none([row.get("answer_quality_score") for row in rows]),
        "citation_present_rate": round(
            sum(1 for row in rows if row.get("citation_present")) / count, 4
        ),
        "citation_valid_rate": round(
            sum(1 for row in rows if row.get("citation_valid")) / count, 4
        ),
        "non_empty_rate": round(
            sum(1 for row in rows if row.get("answer_non_empty")) / count, 4
        ),
        "verdict_counts": dict(sorted(verdicts.items())),
    }


def _is_reusable_judge_entry(entry: Mapping[str, Any] | None) -> bool:
    if not isinstance(entry, Mapping):
        return False
    verdict = str(entry.get("verdict") or "").strip().upper()
    return verdict in _REUSABLE_VERDICTS and not entry.get("judge_error")


def _build_unjudged_entry(
    question: EvalQuestion,
    run_result: Mapping[str, Any],
) -> dict[str, Any]:
    output = run_result.get("output") or {}
    answer = str(output.get("response") or "").strip()
    rag_docs = list(output.get("rag_documents") or [])
    graph_docs = list(output.get("graph_documents") or [])
    citation_info = evaluate_citations(
        answer,
        rag_count=len(rag_docs),
        graph_count=len(graph_docs),
    )
    number_info = compute_number_recall(answer, question.sample_answer)
    return {
        "question_id": question.question_id,
        "category": question.category,
        "question": question.question,
        "sample_answer": question.sample_answer,
        "response": answer,
        "answer_non_empty": bool(answer),
        "rag_doc_count": len(rag_docs),
        "graph_doc_count": len(graph_docs),
        "status_worthy": list((run_result.get("input") or {}).get("status_worthy") or []),
        "semantic_similarity": None,
        **citation_info,
        **number_info,
        "faithfulness": None,
        "answer_correctness": None,
        "answer_relevancy": None,
        "context_sufficiency": None,
        "verdict": "UNJUDGED",
        "hallucinated_claims": [],
        "missing_facts": [],
        "numeric_or_policy_errors": [],
        "rationale": "",
        "judge_error": None,
        "execution_error": output.get("execution_error"),
        "answer_quality_score": None,
        "timings_ms": dict(run_result.get("timings_ms") or {}),
        "rag_documents": rag_docs,
        "graph_documents": graph_docs,
    }


def resolve_checkpoint_path(
    output_path: Path | None,
    checkpoint_path: Path | None,
) -> Path | None:
    """Resolve explicit checkpoint path or derive <output>.checkpoint.json."""
    if checkpoint_path is not None:
        return checkpoint_path.expanduser().resolve()
    if output_path is not None:
        resolved = output_path.expanduser().resolve()
        return resolved.with_name(f"{resolved.stem}.checkpoint.json")
    return None


class _AnswerEvalCheckpoint:
    """Persist Phase 1 predictions and Phase 2 judge results incrementally."""

    def __init__(
        self,
        path: Path,
        *,
        questions: Sequence[EvalQuestion],
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.path = path
        self.questions = list(questions)
        self.config: dict[str, Any] = dict(config or {})
        self.predictions: dict[str, dict[str, Any]] = {}
        self.judged_entries: dict[str, dict[str, Any]] = {}

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        questions: Sequence[EvalQuestion],
        config: Mapping[str, Any] | None = None,
    ) -> _AnswerEvalCheckpoint:
        checkpoint = cls(path, questions=questions, config=config)
        if not path.is_file():
            return checkpoint
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _LOGGER.warning("Ignoring unreadable checkpoint %s: %s", path, exc)
            return checkpoint
        if not isinstance(payload, dict):
            return checkpoint
        if not checkpoint.config and isinstance(payload.get("config"), dict):
            checkpoint.config = dict(payload["config"])

        raw_predictions = payload.get("predictions")
        if isinstance(raw_predictions, dict):
            for qid, run_result in raw_predictions.items():
                if isinstance(qid, str) and isinstance(run_result, dict):
                    checkpoint.predictions[qid] = run_result

        for item in payload.get("per_query") or []:
            if not isinstance(item, dict):
                continue
            qid = str(item.get("question_id") or "")
            if not qid:
                continue
            if qid not in checkpoint.predictions:
                checkpoint.predictions[qid] = {
                    "input": {
                        "query": str(item.get("question") or ""),
                        "status_worthy": list(item.get("status_worthy") or []),
                    },
                    "output": {
                        "response": str(item.get("response") or ""),
                        "rag_documents": list(item.get("rag_documents") or []),
                        "graph_documents": list(item.get("graph_documents") or []),
                        "execution_error": item.get("execution_error"),
                    },
                    "timings_ms": dict(item.get("timings_ms") or {}),
                }
            if _is_reusable_judge_entry(item):
                checkpoint.judged_entries[qid] = dict(item)
        return checkpoint

    def get_reusable_prediction(self, qid: str) -> dict[str, Any] | None:
        run_result = self.predictions.get(qid)
        if not isinstance(run_result, dict):
            return None
        output = run_result.get("output") or {}
        if output.get("execution_error"):
            return None
        return run_result

    def record_prediction(self, qid: str, run_result: dict[str, Any]) -> None:
        self.predictions[qid] = run_result
        self.save()

    def record_judged_entry(self, entry: dict[str, Any]) -> None:
        qid = str(entry.get("question_id") or "")
        if qid:
            self.judged_entries[qid] = dict(entry)
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        per_query: list[dict[str, Any]] = []
        for question in self.questions:
            qid = question.question_id
            if qid in self.judged_entries:
                per_query.append(self.judged_entries[qid])
            elif qid in self.predictions:
                per_query.append(_build_unjudged_entry(question, self.predictions[qid]))

        payload = {
            "config": self.config,
            "total_questions": len(self.questions),
            "completed_predictions": len(self.predictions),
            "completed_judged": sum(
                1 for item in self.judged_entries.values() if _is_reusable_judge_entry(item)
            ),
            "predictions": self.predictions,
            "per_query": per_query,
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        tmp_path = self.path.with_suffix(f"{self.path.suffix}.tmp")
        tmp_path.write_text(serialized, encoding="utf-8")
        for attempt in range(5):
            try:
                tmp_path.replace(self.path)
                return
            except PermissionError:
                if attempt < 4:
                    sleep(0.1 * (attempt + 1))
                    continue
        # Fallback when Windows indexer/editor holds a transient lock on replace().
        self.path.write_text(serialized, encoding="utf-8")
        tmp_path.unlink(missing_ok=True)


def evaluate_answers(
    runs: Sequence[tuple[EvalQuestion, Mapping[str, Any]]],
    *,
    judge_generator: TextGenerator | None = None,
    judge_settings: JudgeSettings | None = None,
    embedding_encoder: Any | None = None,
    doc_source_names: Mapping[str, str] | None = None,
    k_values: Sequence[int] = (1, 3, 5),
    reranker_enabled: bool = False,
    existing_entries: Mapping[str, Mapping[str, Any]] | None = None,
    on_entry: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Evaluate end-to-end answers (judge + semantic similarity + policy hygiene + retrieval)."""
    settings = judge_settings or JudgeSettings(_env_file=None)
    embedding_cache: dict[str, list[float]] = {}

    def _encode_cached(text: str) -> list[float]:
        normalized = text.strip()
        if normalized not in embedding_cache:
            embedding_cache[normalized] = list(embedding_encoder.encode(normalized))
        return embedding_cache[normalized]

    per_query: list[dict[str, Any]] = []
    by_category_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    retrieval_ms_list: list[float] = []
    generation_ms_list: list[float] = []
    total_ms_list: list[float] = []
    judge_calls_made = 0

    for question, run_result in runs:
        cached_entry = (existing_entries or {}).get(question.question_id)
        if judge_generator is not None and _is_reusable_judge_entry(cached_entry):
            entry = dict(cached_entry)
            timings = run_result.get("timings_ms") or entry.get("timings_ms") or {}
            if isinstance(timings.get("retrieval"), (int, float)):
                retrieval_ms_list.append(float(timings["retrieval"]))
            if isinstance(timings.get("answer_generation"), (int, float)):
                generation_ms_list.append(float(timings["answer_generation"]))
            if isinstance(timings.get("total"), (int, float)):
                total_ms_list.append(float(timings["total"]))
            per_query.append(entry)
            by_category_rows[question.category or "Uncategorized"].append(entry)
            if on_entry is not None:
                on_entry(entry)
            continue

        output = run_result.get("output") or {}
        answer = str(output.get("response") or "").strip()
        rag_docs = list(output.get("rag_documents") or [])
        graph_docs = list(output.get("graph_documents") or [])
        contexts = build_context_entries(run_result)

        citation_info = evaluate_citations(
            answer,
            rag_count=len(rag_docs),
            graph_count=len(graph_docs),
        )
        number_info = compute_number_recall(answer, question.sample_answer)

        semantic_sim: float | None = None
        if embedding_encoder is not None and answer and question.sample_answer:
            semantic_sim = compute_cosine_similarity(
                _encode_cached(answer),
                _encode_cached(question.sample_answer),
            )

        judge_result: dict[str, Any] | None = None
        judge_error: str | None = None
        if judge_generator is not None:
            if judge_calls_made > 0 and settings.delay_seconds > 0:
                sleep(settings.delay_seconds)
            judge_calls_made += 1
            try:
                judge_result = judge_single_answer(
                    judge_generator,
                    question=question.question,
                    answer=answer,
                    reference=question.sample_answer,
                    contexts=contexts,
                    max_tokens=settings.max_tokens,
                    timeout_seconds=settings.timeout_seconds,
                    max_retries=settings.max_retries,
                    retry_backoff_seconds=settings.retry_backoff_seconds,
                )
            except Exception as exc:  # noqa: BLE001
                judge_error = str(exc)
                _LOGGER.error("Judge failed for %s: %s", question.question_id, exc)

        quality_score = _compute_quality_score(
            judge_scores=judge_result,
            semantic_similarity=semantic_sim,
        )
        timings = run_result.get("timings_ms") or {}
        if isinstance(timings.get("retrieval"), (int, float)):
            retrieval_ms_list.append(float(timings["retrieval"]))
        if isinstance(timings.get("answer_generation"), (int, float)):
            generation_ms_list.append(float(timings["answer_generation"]))
        if isinstance(timings.get("total"), (int, float)):
            total_ms_list.append(float(timings["total"]))

        entry: dict[str, Any] = {
            "question_id": question.question_id,
            "category": question.category,
            "question": question.question,
            "sample_answer": question.sample_answer,
            "response": answer,
            "answer_non_empty": bool(answer),
            "rag_doc_count": len(rag_docs),
            "graph_doc_count": len(graph_docs),
            "status_worthy": list((run_result.get("input") or {}).get("status_worthy") or []),
            "semantic_similarity": semantic_sim,
            **citation_info,
            **number_info,
            "faithfulness": judge_result["faithfulness"] if judge_result else None,
            "answer_correctness": judge_result["answer_correctness"] if judge_result else None,
            "answer_relevancy": judge_result["answer_relevancy"] if judge_result else None,
            "context_sufficiency": judge_result["context_sufficiency"] if judge_result else None,
            "verdict": (
                judge_result["verdict"]
                if judge_result
                else ("ERROR" if judge_error else "UNJUDGED")
            ),
            "hallucinated_claims": judge_result["hallucinated_claims"] if judge_result else [],
            "missing_facts": judge_result["missing_facts"] if judge_result else [],
            "numeric_or_policy_errors": (
                judge_result["numeric_or_policy_errors"] if judge_result else []
            ),
            "rationale": judge_result["rationale"] if judge_result else "",
            "judge_error": judge_error,
            "execution_error": output.get("execution_error"),
            "answer_quality_score": quality_score,
            "timings_ms": dict(timings),
            # Preserve raw retrieved outputs for offline re-judging.
            "rag_documents": rag_docs,
            "graph_documents": graph_docs,
        }
        per_query.append(entry)
        by_category_rows[question.category or "Uncategorized"].append(entry)
        if on_entry is not None:
            on_entry(entry)

    retrieval_report = evaluate_retrieval(
        runs,
        doc_source_names=doc_source_names,
        k_values=normalize_k_values(k_values),
        reranker_enabled=reranker_enabled,
    )

    return {
        "total_questions": len(runs),
        "answer_metrics": _aggregate_answer_rows(per_query),
        "by_category": {
            category: _aggregate_answer_rows(rows)
            for category, rows in sorted(by_category_rows.items())
        },
        "latency_ms": {
            "retrieval_avg": _mean_or_none(retrieval_ms_list),
            "generation_avg": _mean_or_none(generation_ms_list),
            "total_avg": _mean_or_none(total_ms_list),
        },
        "retrieval": {
            "k_values": retrieval_report["k_values"],
            "routing_counts": retrieval_report["routing_counts"],
            "reranker_fallback_count": retrieval_report["reranker_fallback_count"],
            "chunk": retrieval_report["chunk"],
            "doc": retrieval_report["doc"],
        },
        "per_query": per_query,
    }


def load_predictions_for_rejudge(
    predictions_path: Path,
    *,
    dataset_path: Path | None = None,
    max_questions: int = 0,
) -> tuple[list[tuple[EvalQuestion, dict[str, Any]]], dict[str, Any]]:
    """Load saved per_query predictions so they can be re-scored offline."""
    resolved = predictions_path.expanduser().resolve()
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("per_query"), list):
        raise TypeError(f"Predictions file {resolved} must contain a JSON object with 'per_query'")

    dataset_lookup: dict[str, EvalQuestion] = {}
    if dataset_path is not None:
        for question in load_eval_dataset(dataset_path):
            dataset_lookup[question.question_id] = question

    runs: list[tuple[EvalQuestion, dict[str, Any]]] = []
    for item in payload["per_query"]:
        qid = str(item.get("question_id") or f"Q{len(runs) + 1:02d}")
        if qid in dataset_lookup:
            question = dataset_lookup[qid]
        else:
            question = EvalQuestion(
                question_id=qid,
                question=str(item.get("question") or ""),
                category=item.get("category"),
                sample_answer=item.get("sample_answer"),
            )
        run_result = {
            "input": {
                "query": question.question,
                "status_worthy": list(item.get("status_worthy") or []),
            },
            "output": {
                "response": str(item.get("response") or ""),
                "rag_documents": list(item.get("rag_documents") or []),
                "graph_documents": list(item.get("graph_documents") or []),
            },
            "timings_ms": dict(item.get("timings_ms") or {}),
        }
        runs.append((question, run_result))
        if max_questions > 0 and len(runs) >= max_questions:
            break

    return runs, dict(payload.get("config") or {})


def load_judged_entries_from_report(predictions_path: Path) -> dict[str, dict[str, Any]]:
    """Extract reusable PASS/PARTIAL/FAIL entries from a saved report or checkpoint."""
    resolved = predictions_path.expanduser().resolve()
    if not resolved.is_file():
        return {}
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}
    reusable: dict[str, dict[str, Any]] = {}
    for item in payload.get("per_query") or []:
        if not isinstance(item, dict):
            continue
        qid = str(item.get("question_id") or "")
        if qid and _is_reusable_judge_entry(item):
            reusable[qid] = dict(item)
    return reusable


def write_csv_report(report: Mapping[str, Any], output_path: Path) -> None:
    """Export per-query answer evaluation scores to CSV."""
    resolved = output_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "question_id",
        "category",
        "verdict",
        "answer_quality_score",
        "faithfulness",
        "answer_correctness",
        "answer_relevancy",
        "context_sufficiency",
        "semantic_similarity",
        "number_recall",
        "citation_present",
        "citation_valid",
        "rag_doc_count",
        "graph_doc_count",
        "rationale",
        "missing_facts",
        "numeric_or_policy_errors",
        "judge_error",
    ]
    with resolved.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in report.get("per_query") or []:
            row = {key: item.get(key) for key in fieldnames}
            row["missing_facts"] = "; ".join(item.get("missing_facts") or [])
            row["numeric_or_policy_errors"] = "; ".join(item.get("numeric_or_policy_errors") or [])
            writer.writerow(row)


def _fmt_score(value: float | None, *, percent: bool = False) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%" if percent else f"{value:.4f}"


def format_answer_eval_report(report: Mapping[str, Any]) -> str:
    """Format an end-to-end answer evaluation report for terminal readability."""
    lines: list[str] = []
    config = report.get("config") or {}
    lines.append("=== CAU HINH DANH GIA END-TO-END ANSWER ===")
    if config:
        lines.append(
            f"Mode: {config.get('mode', 'live')} | Dataset: {config.get('dataset', '?')} | "
            f"Generator: {config.get('generator_provider', '?')}/{config.get('generator_model', '?')} | "
            f"Judge: {config.get('judge_provider', 'OFF')}/{config.get('judge_model', 'OFF')}"
        )
        lines.append(
            f"graph_rag={'ON' if config.get('graph_rag') else 'OFF'} | "
            f"reranker={'ON' if config.get('reranker') else 'OFF'} | "
            f"max_per_doc={config.get('max_chunks_per_doc') or 'OFF'} | "
            f"limit={config.get('limit', '?')}"
        )

    summary = report.get("answer_metrics") or {}
    total = report.get("total_questions", 0)
    lines.append(f"\n=== END-TO-END ANSWER METRICS ({total} cau hoi) ===")
    lines.append(
        f"Quality Score:       {_fmt_score(summary.get('answer_quality_score'))} | "
        f"Verdicts: {summary.get('verdict_counts', {})}"
    )
    lines.append(
        f"Faithfulness:        {_fmt_score(summary.get('faithfulness'))} | "
        f"Correctness:  {_fmt_score(summary.get('answer_correctness'))}"
    )
    lines.append(
        f"Answer Relevancy:    {_fmt_score(summary.get('answer_relevancy'))} | "
        f"Ctx Suffic.:  {_fmt_score(summary.get('context_sufficiency'))}"
    )
    lines.append(
        f"Semantic Sim (bge):  {_fmt_score(summary.get('semantic_similarity'))} | "
        f"Number Recall:{_fmt_score(summary.get('number_recall'), percent=True)}"
    )
    lines.append(
        f"Citation Present:    {_fmt_score(summary.get('citation_present_rate'), percent=True)} | "
        f"Citation Valid:{_fmt_score(summary.get('citation_valid_rate'), percent=True)}"
    )

    latency = report.get("latency_ms") or {}
    if any(latency.get(k) is not None for k in ("retrieval_avg", "generation_avg", "total_avg")):
        lines.append(
            f"Latency avg (ms):    retrieval={latency.get('retrieval_avg')} | "
            f"generation={latency.get('generation_avg')} | total={latency.get('total_avg')}"
        )

    retrieval = report.get("retrieval") or {}
    chunk_by_k = (retrieval.get("chunk") or {}).get("metrics_by_k") or {}
    doc_by_k = (retrieval.get("doc") or {}).get("metrics_by_k") or {}
    if chunk_by_k:
        max_k = str(max(int(k) for k in chunk_by_k))
        c = chunk_by_k[max_k]
        d = doc_by_k.get(max_k) or {}
        lines.append(
            f"Retrieval @{max_k}:        Chunk Hit={_fmt_score(c.get('hit_rate'), percent=True)} "
            f"Rec={_fmt_score(c.get('recall'), percent=True)} | "
            f"Doc Hit={_fmt_score(d.get('hit_rate'), percent=True)}"
        )

    issues = [
        item
        for item in (report.get("per_query") or [])
        if item.get("verdict") in {"FAIL", "PARTIAL", "ERROR"}
    ]
    if issues:
        lines.append(f"\n=== CAU HOI CAN XEM LAI ({len(issues)}) ===")
        for item in issues:
            reason = item.get("judge_error") or item.get("rationale") or "(khong co ghi chu)"
            extras = []
            if item.get("numeric_or_policy_errors"):
                extras.append("loi_so_lieu=" + ", ".join(item["numeric_or_policy_errors"]))
            if item.get("missing_facts"):
                extras.append("thieu=" + ", ".join(item["missing_facts"]))
            extra_str = f" | {' ; '.join(extras)}" if extras else ""
            lines.append(
                f"  - {item['question_id']} [{item['verdict']}] "
                f"faith={_fmt_score(item.get('faithfulness'))} "
                f"corr={_fmt_score(item.get('answer_correctness'))}: {reason}{extra_str}"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate end-to-end RAG + GraphRAG answer quality (LLM-as-a-Judge + bge-m3 + policy checks)."
    )
    parser.add_argument("--merchant-id", help="Trusted merchant scope (required in live mode)")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evaluation/rag/golden_dataset_mini.json"),
        help="Path to evaluation dataset JSON (default: evaluation/rag/golden_dataset_mini.json)",
    )
    parser.add_argument(
        "--from-predictions",
        type=Path,
        help="Offline mode: re-judge predictions from a previously saved answer_eval JSON report",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Top-K chunks per retrieval source passed to the answer generator (default: 5)",
    )
    parser.add_argument(
        "--k",
        default="1,3,5",
        help="Comma-separated K cutoffs for accompanying retrieval metrics (default: 1,3,5)",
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
        help="Override RETRIEVAL_ENABLE_RERANKER",
    )
    parser.add_argument(
        "--max-chunks-per-doc",
        type=int,
        help="Optional diversity cap per doc_id after reranking (0 disables cap)",
    )
    parser.add_argument(
        "--disable-llm-augmentations",
        action="store_true",
        help="Disable query classification, query rewriting, and HyDE during retrieval",
    )
    parser.add_argument(
        "--with-graph",
        action="store_true",
        help="Enable Neo4j GraphRAG context during answer generation",
    )
    parser.add_argument(
        "--judge-provider",
        choices=("groq", "genai", "openai"),
        help="Override EVAL_JUDGE_PROVIDER",
    )
    parser.add_argument("--judge-model", help="Override EVAL_JUDGE_MODEL")
    parser.add_argument("--judge-api-key", help="Override EVAL_JUDGE_API_KEY")
    parser.add_argument("--judge-base-url", help="Override EVAL_JUDGE_BASE_URL")
    parser.add_argument(
        "--delay-seconds",
        type=float,
        help="Optional delay between judge API calls to respect strict RPM tiers",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="Skip LLM-as-a-Judge (compute only bge-m3 semantic similarity, number recall, citations, and retrieval)",
    )
    parser.add_argument(
        "--no-semantic-sim",
        action="store_true",
        help="Skip loading BAAI/bge-m3 semantic similarity (useful for fast offline re-judge)",
    )
    parser.add_argument("--output", type=Path, help="Optional path to write full JSON report")
    parser.add_argument("--csv", type=Path, help="Optional path to write per-query CSV report")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional checkpoint JSON path (defaults to <output>.checkpoint.json when --output is set)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from --checkpoint (or <output>.checkpoint.json), skipping completed predictions and judged rows",
    )
    parser.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    return parser


def _build_judge_settings(args: argparse.Namespace) -> JudgeSettings:
    base = JudgeSettings()
    updates: dict[str, Any] = {}
    if args.judge_provider:
        updates["provider"] = args.judge_provider
    if args.judge_model:
        updates["model"] = args.judge_model
    if args.judge_api_key:
        updates["api_key"] = SecretStr(args.judge_api_key)
    if args.judge_base_url:
        updates["base_url"] = args.judge_base_url
    if args.delay_seconds is not None:
        updates["delay_seconds"] = args.delay_seconds
    return base.model_copy(update=updates) if updates else base


def main(argv: Sequence[str] | None = None) -> int:
    from observability.config import configure_logging
    from rag.embedding.embedding import Sentence_transformer
    from rag.retrieval.query_encoder import SentenceTransformerQueryEncoder
    from scripts.query import QueryRuntime, load_retrieval_models

    configure_logging()
    args = build_parser().parse_args(argv)

    try:
        cutoffs = parse_k_list(args.k)
    except ValueError as exc:
        print(f"Invalid --k value: {exc}", file=sys.stderr)
        return 1

    judge_settings = _build_judge_settings(args)
    judge_generator: TextGenerator | None = None
    if not args.no_judge:
        try:
            judge_generator = create_judge_generator(judge_settings)
        except Exception as exc:  # noqa: BLE001
            print(f"Judge initialization failed: {exc}", file=sys.stderr)
            return 1

    checkpoint_path = resolve_checkpoint_path(args.output, args.checkpoint)
    try:
        if args.from_predictions is not None:
            runs, prev_config = load_predictions_for_rejudge(
                args.from_predictions,
                dataset_path=args.dataset if args.dataset.exists() else None,
                max_questions=args.max_questions,
            )
            questions = [question for question, _ in runs]
            checkpoint = (
                (
                    _AnswerEvalCheckpoint.load(checkpoint_path, questions=questions, config=prev_config)
                    if args.resume
                    else _AnswerEvalCheckpoint(checkpoint_path, questions=questions, config=prev_config)
                )
                if checkpoint_path is not None
                else None
            )
            if checkpoint is not None and not args.resume:
                for question, run_result in runs:
                    checkpoint.predictions[question.question_id] = run_result
            existing_entries: dict[str, dict[str, Any]] = {}
            if args.resume:
                existing_entries.update(load_judged_entries_from_report(args.from_predictions))
                if checkpoint is not None:
                    existing_entries.update(checkpoint.judged_entries)

            encoder = None
            if not args.no_semantic_sim:
                encoder = SentenceTransformerQueryEncoder(model=Sentence_transformer().load_model())
            judged_count = 0

            def _on_offline_entry(entry: dict[str, Any]) -> None:
                nonlocal judged_count
                judged_count += 1
                if checkpoint is not None:
                    checkpoint.record_judged_entry(entry)
                if not args.json:
                    print(
                        f"[{judged_count}/{len(runs)}] Judged {entry['question_id']} [{entry['verdict']}]",
                        file=sys.stderr,
                    )

            report = evaluate_answers(
                runs,
                judge_generator=judge_generator,
                judge_settings=judge_settings,
                embedding_encoder=encoder,
                k_values=cutoffs,
                reranker_enabled=bool(prev_config.get("reranker")),
                existing_entries=existing_entries or None,
                on_entry=_on_offline_entry,
            )
            report["config"] = {
                **prev_config,
                "mode": "offline_rejudge",
                "source_predictions": str(args.from_predictions),
                "judge_provider": None if args.no_judge else judge_settings.provider,
                "judge_model": None if args.no_judge else judge_settings.model,
            }
        else:
            if not args.merchant_id:
                print("--merchant-id is required in live mode", file=sys.stderr)
                return 1
            questions = load_eval_dataset(args.dataset, max_questions=args.max_questions)
            retrieval_settings = resolve_eval_settings(
                get_retrieval_settings(),
                reranker_override=args.reranker,
                disable_llm_augmentations=args.disable_llm_augmentations,
                max_chunks_per_doc=args.max_chunks_per_doc,
            )
            print("Dang nap model va khoi tao pipeline danh gia end-to-end answer...", file=sys.stderr)
            query_encoder, reranker, _ = load_retrieval_models(retrieval_settings)
            eval_limit = max(args.limit, cutoffs[-1])
            with QueryRuntime(
                query_encoder=query_encoder,
                reranker=reranker,
                enable_llm=True,
                enable_graph=args.with_graph,
                retrieval_settings=retrieval_settings,
            ) as runtime:
                doc_source_names = runtime.get_doc_source_names(args.merchant_id)
                runtime_config = {
                    **runtime.config_snapshot(
                        merchant_id=args.merchant_id,
                        limit=eval_limit,
                        skip_generation=False,
                    ),
                    "mode": "live",
                    "dataset": str(args.dataset),
                    "generator_provider": retrieval_settings.llm_provider,
                    "generator_model": retrieval_settings.llm_model,
                    "judge_provider": None if args.no_judge else judge_settings.provider,
                    "judge_model": None if args.no_judge else judge_settings.model,
                }
                checkpoint = (
                    (
                        _AnswerEvalCheckpoint.load(
                            checkpoint_path,
                            questions=questions,
                            config=runtime_config,
                        )
                        if args.resume
                        else _AnswerEvalCheckpoint(
                            checkpoint_path,
                            questions=questions,
                            config=runtime_config,
                        )
                    )
                    if checkpoint_path is not None
                    else None
                )
                if checkpoint is not None:
                    checkpoint.config = runtime_config

                runs = []
                for idx, question in enumerate(questions, start=1):
                    reused = (
                        checkpoint.get_reusable_prediction(question.question_id)
                        if args.resume and checkpoint is not None
                        else None
                    )
                    if reused is not None:
                        print(
                            f"[{idx}/{len(questions)}] Reusing cached prediction {question.question_id}.",
                            file=sys.stderr,
                        )
                        runs.append((question, reused))
                        continue

                    print(
                        f"[{idx}/{len(questions)}] Generating {question.question_id}...",
                        file=sys.stderr,
                    )
                    try:
                        result = runtime.execute(
                            question.question,
                            merchant_id=args.merchant_id,
                            limit=eval_limit,
                            skip_generation=False,
                        )
                    except Exception as exc:  # noqa: BLE001
                        _LOGGER.error("Execution failed for %s: %s", question.question_id, exc)
                        result = {
                            "input": {"query": question.question, "status_worthy": []},
                            "output": {
                                "response": "",
                                "score": 0.0,
                                "rag_documents": [],
                                "graph_documents": [],
                                "execution_error": str(exc),
                            },
                            "timings_ms": {},
                        }
                    runs.append((question, result))
                    if checkpoint is not None:
                        checkpoint.record_prediction(question.question_id, result)

            judged_count = 0

            def _on_live_entry(entry: dict[str, Any]) -> None:
                nonlocal judged_count
                judged_count += 1
                if checkpoint is not None:
                    checkpoint.record_judged_entry(entry)
                if not args.json:
                    print(
                        f"[{judged_count}/{len(runs)}] Judged {entry['question_id']} [{entry['verdict']}]",
                        file=sys.stderr,
                    )

            report = evaluate_answers(
                runs,
                judge_generator=judge_generator,
                judge_settings=judge_settings,
                embedding_encoder=None if args.no_semantic_sim else query_encoder,
                doc_source_names=doc_source_names,
                k_values=cutoffs,
                reranker_enabled=retrieval_settings.enable_reranker,
                existing_entries=(
                    checkpoint.judged_entries if args.resume and checkpoint is not None else None
                ),
                on_entry=_on_live_entry,
            )
            report["config"] = runtime_config
    except Exception as exc:  # noqa: BLE001
        print(f"End-to-end answer evaluation failed: {exc}", file=sys.stderr)
        return 1

    if args.output is not None:
        out_path = args.output.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.csv is not None:
        write_csv_report(report, args.csv)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_answer_eval_report(report))
        if args.output is not None:
            print(f"\nDa luu bao cao JSON tai: {args.output}")
        if args.csv is not None:
            print(f"Da luu bao cao CSV tai: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
