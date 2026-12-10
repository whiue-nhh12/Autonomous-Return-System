"""Lightweight two-stage routing for user retrieval queries."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from rag.core.schemas.retrieval_schemas import Query

_REWRITE_TERMS = (
    "nó", "chúng", "cái kia", "cái này", "điều đó", "trường hợp đó", "họ", "ở đó",
)
_GRAPH_TERMS = (
    "đối với", "trong trường hợp", "nếu", "trừ khi", "điều kiện", "liên quan đến",
    "áp dụng cho", "được áp dụng", "yêu cầu", "ngoại lệ", "thời hạn", "trong vòng",
    "unless", "provided that", "subject to",
)
_MULTIDOC_TERMS = (
    "so sánh",
    "khác nhau",
    "khác biệt",
    "tổng hợp",
    "đối chiếu",
    "v1 và v2",
    "so với bản",
    "bản cũ và bản",
)
_MULTIDOC_PATTERNS = (
    re.compile(r"(?<!\w)giữa\b.+\bvà\b", flags=re.IGNORECASE),
    re.compile(r"(?<!\w)liệt kê\b.+\bđối với\b", flags=re.IGNORECASE),
    re.compile(r"\bkhác\b.+\b(?:ra\s+sao|như\s+thế\s+nào)\b", flags=re.IGNORECASE),
    re.compile(r",\s*còn\b", flags=re.IGNORECASE),
    re.compile(r",\s*và\s+(?:nếu|khi|cách|xu|phí|bảo\s+hành|chứng\s+cứ)\b", flags=re.IGNORECASE),
    re.compile(r"\bvà\s+(?:gửi ở đâu|nơi gửi|thủ tục duyệt|cách duyệt)\b", flags=re.IGNORECASE),
    re.compile(r"\bv1\b.+\bv2\b|\bv2\b.+\bv1\b", flags=re.IGNORECASE),
)
_DEFAULT_ROUTING_DOMAINS_PATH = Path(__file__).resolve().parents[1] / "data" / "routing_domains.json"
_ALLOWED_LABELS = {"HYPE", "QueryRewrite", "GraphRag", "MultiDoc", "Normal"}
_LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=8)
def load_routing_domains(
    path: Path | None = None,
) -> tuple[tuple[tuple[str, re.Pattern[str]], ...], str]:
    """Load compiled domain regexes and a formatted LLM catalog from routing_domains.json."""
    resolved = (path or _DEFAULT_ROUTING_DOMAINS_PATH).resolve()
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    raw_domains = payload.get("domains") if isinstance(payload, dict) else None
    if not isinstance(raw_domains, list):
        raise TypeError(f"Routing domains file must contain a 'domains' list: {resolved}")

    compiled: list[tuple[str, re.Pattern[str]]] = []
    industry_labels: list[str] = []
    cross_cutting_labels: list[str] = []
    for entry in raw_domains:
        if not isinstance(entry, dict):
            continue
        domain_id = str(entry.get("id") or "").strip()
        label = str(entry.get("label") or domain_id).strip()
        group = str(entry.get("group") or "industry").strip().casefold()
        patterns = [str(p).strip() for p in (entry.get("patterns") or []) if str(p).strip()]
        if not domain_id or not patterns:
            continue
        compiled.append((domain_id, re.compile("|".join(patterns), re.IGNORECASE)))
        if group == "cross_cutting":
            cross_cutting_labels.append(label)
        else:
            industry_labels.append(label)

    parts: list[str] = []
    if industry_labels:
        parts.append(f"Industry categories: {', '.join(industry_labels)}.")
    if cross_cutting_labels:
        parts.append(f"Cross-cutting policies: {', '.join(cross_cutting_labels)}.")
    return tuple(compiled), " ".join(parts)


class QueryClassifier:
    """Apply lexical routing first, then optionally ask an LLM for additional labels.

    Lexical labels are preserved when the LLM runs. That keeps strong rewrite and
    graph signals from being discarded by a single LLM classification response.
    """

    def __init__(
        self,
        generator=None,
        *,
        max_tokens: int = 256,
        timeout_seconds: float = 10.0,
        routing_domains_path: str | Path | None = None,
    ) -> None:
        if max_tokens <= 0 or timeout_seconds <= 0:
            raise ValueError("LLM limits must be positive")
        self.generator = generator
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        domains_path = Path(routing_domains_path) if routing_domains_path is not None else None
        self._domain_patterns, self._domain_catalog = load_routing_domains(domains_path)

    def classify(self, query: str | Query, *, history: Iterable[str] | None = None) -> Query:
        result = query if isinstance(query, Query) else Query(query=query)
        text = result.rewritten_query or result.query
        folded = text.casefold()
        labels = set(result.status_worthy)
        if any(self._contains_term(folded, term) for term in _REWRITE_TERMS):
            labels.add("QueryRewrite")
        if any(self._contains_term(folded, term) for term in _GRAPH_TERMS):
            labels.add("GraphRag")
        if any(self._contains_term(folded, term) for term in _MULTIDOC_TERMS) or any(
            pattern.search(folded) for pattern in _MULTIDOC_PATTERNS
        ):
            labels.add("MultiDoc")
        matched_domains = [name for name, pattern in self._domain_patterns if pattern.search(folded)]
        if len(matched_domains) >= 2:
            labels.add("MultiDoc")
            labels.add("GraphRag")

        if self.generator is not None:
            try:
                labels.update(self._classify_with_llm(text, history=history))
            except Exception:
                _LOGGER.exception("LLM query classification failed; using lexical labels")
        labels.discard("Normal")
        if not labels:
            labels.add("Normal")
        return result.model_copy(
            update={
                "status_worthy": [
                    label
                    for label in ("QueryRewrite", "GraphRag", "MultiDoc", "HYPE", "Normal")
                    if label in labels
                ]
            }
        )

    @staticmethod
    def _contains_term(text: str, term: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, flags=re.IGNORECASE) is not None

    def _classify_with_llm(self, query: str, *, history: Iterable[str] | None) -> set[str]:
        context = "\n".join(str(item) for item in (history or []))
        catalog_clause = (
            f"Known policy catalog: {self._domain_catalog} " if self._domain_catalog else ""
        )
        prompt = (
            "Classify the retrieval query. Return JSON only as "
            '{"status_worthy": ["GraphRag"]}. Allowed labels: QueryRewrite, GraphRag, MultiDoc, HYPE, Normal. '
            "Use QueryRewrite when resolving a pronoun or reference requires prior conversation context. "
            "Use GraphRag when answering requires conditions, constraints, or relationships among facts. "
            "Use MultiDoc when the query touches >= 2 distinct policy categories, compares versions (v1 vs v2), "
            "or combines a product/shipping rule with a cross-cutting rule (e.g. Xu, Vi PayViet, bao hanh, dong kiem, tranh chap, chung cu). "
            "Also include GraphRag whenever MultiDoc combines rules/conditions across policies. "
            "Use Normal only for simple single-document lookup. Use HYPE only when hypothetical-document expansion is useful. "
            f"{catalog_clause}"
            "Return one or more labels and do not invent query details.\n"
            f"HISTORY:\n{context or '(none)'}\nQUERY:\n{query}"
        )
        response = self.generator.generate(
            prompt,
            max_tokens=self.max_tokens,
            timeout_seconds=self.timeout_seconds,
        )
        payload = self._parse_json(response)
        values = payload.get("status_worthy")
        if not isinstance(values, list) or any(value not in _ALLOWED_LABELS for value in values):
            raise ValueError("Query classifier returned invalid status_worthy labels")
        return set(values)

    @staticmethod
    def _parse_json(response: str) -> dict:
        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
        payload = json.loads(cleaned)
        if not isinstance(payload, dict):
            raise TypeError("LLM response must be a JSON object")
        return payload
