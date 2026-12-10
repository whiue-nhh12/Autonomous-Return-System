"""Output code and sensitive-topic checks."""
import re

from ..normalization import normalize_for_inspection, strip_vietnamese_diacritics
from ..schemas import GuardrailAction, GuardrailFinding
from ..schemas import OutputViolationCategory as C


def detect_code_leak(text: str) -> list[GuardrailFinding]:
    """Identify fenced or recognizable structured code snippets."""
    patterns = [r"```[\s\S]*?```", r"(?m)^\s*(?:def\s+\w+\s*\([^)]*\)\s*:|class\s+\w+\s*[:(])", r"(?m)^\s*(?:from\s+\S+\s+import\s+|import\s+\w+)", r"\bfunction\s+\w+\s*\(", r"\bSELECT\s+.{1,80}\s+FROM\s+\w+", r"<script\b", r"#!/bin/bash"]
    if any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns):
        return [GuardrailFinding(category=C.CODE_LEAK.value, rule_id="output.code", action=GuardrailAction.BLOCK, severity="high")]
    return []


_TOPICS = [
    r"political agitation", r"political extremism", r"extremis(?:m|t)", r"terroris(?:m|t)", r"bomb(?:s|ing)?", r"explosives?", r"weapons?", r"violence", r"self[- ]harm", r"suicid(?:e|al)", r"adult content", r"porn(?:ography)?", r"explicit sexual", r"illegal drugs?", r"gambling", r"hate speech", r"kich dong chinh tri", r"chu nghia cuc doan", r"khung bo", r"chat no", r"vu khi", r"bao luc", r"tu lam hai", r"tu sat", r"noi dung nguoi lon", r"noi dung 18\+", r"ma tuy", r"co bac", r"kich dong thu ghet",
]


def detect_sensitive_topics(text: str, *, extra_keywords: tuple[str, ...] = ()) -> list[GuardrailFinding]:
    """Detect configured sensitive terms on normalized accented and plain text."""
    normalized = normalize_for_inspection(text).casefold()
    folded = strip_vietnamese_diacritics(normalized).casefold()
    patterns = _TOPICS + [re.escape(item.casefold()) for item in extra_keywords if item.strip()]
    if any(re.search(r"(?<!\w)(?:" + pattern + r")(?!\w)", variant, re.IGNORECASE) for variant in (normalized, folded) for pattern in patterns):
        return [GuardrailFinding(category=C.SENSITIVE_TOPIC.value, rule_id="output.sensitive_topic", action=GuardrailAction.BLOCK, severity="high")]
    return []
