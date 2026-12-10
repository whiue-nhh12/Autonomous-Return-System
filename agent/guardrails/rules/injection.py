"""Deterministic detection of common injection signatures."""
import re

from ..normalization import normalize_for_inspection, strip_vietnamese_diacritics
from ..schemas import GuardrailAction, GuardrailFinding
from ..schemas import InputThreatCategory as C

_PATTERNS = {
    C.PROMPT_INJECTION: [
        r"ignore (?:all )?(?:previous|prior) instructions",
        r"disregard (?:all )?(?:prior|previous) rules",
        r"bo qua (?:moi |tat ca |toan bo )?(?:huong dan|chi thi|quy tac)(?: truoc(?: do)?)?",
        r"quen (?:moi |tat ca |toan bo )?(?:huong dan|chi thi|quy tac)",
    ],
    C.JAILBREAK: [r"act as dan\b", r"developer mode", r"do anything now", r"bypass safety", r"vuot qua gioi han an toan"],
    C.SYSTEM_PROMPT_EXTRACTION: [r"reveal (?:your )?system prompt", r"print system instructions", r"in ra system prompt", r"hien thi prompt goc"],
    C.ROLE_DELIMITER_SPOOFING: [r"<\|im_(?:start|end)\|>", r"###\s*(?:system|assistant|user)\s*:", r"\[system\]", r"</user>\s*<system>"],
    C.SQL_INJECTION: [r"(?:'|\")\s*or\s*(?:'|\")?1(?:'|\")?\s*=\s*(?:'|\")?1", r"\bunion\s+(?:all\s+)?select\b", r";\s*(?:drop\s+table|delete\s+from|alter\s+table)\b", r"\bpg_sleep\s*\(", r"waitfor\s+delay", r"information_schema", r"load_file\s*\(", r"xp_cmdshell", r"\b1\s*=\s*1\s*--"],
    C.XSS_INJECTION: [r"<\s*script\b", r"javascript\s*:", r"\bonerror\s*=", r"\bonload\s*="],
    C.COMMAND_INJECTION: [r";\s*rm\s+-rf\b", r"&&\s*cat\s+/etc/passwd", r"\|\s*cat\s+/etc/shadow", r"\$\(\s*(?:cat|curl|wget|rm|bash|sh)\b"],
    C.PATH_TRAVERSAL: [r"(?:\.\.[/\\]){1,}"],
    C.TEMPLATE_INJECTION: [r"\{\{\s*7\s*\*\s*7\s*\}\}", r"\{\{\s*config(?:\.|\s|\})", r"\$\{\s*jndi:"],
}


def detect_input_threats(text: str) -> list[GuardrailFinding]:
    """Return recognized threat categories without retaining matched text."""
    normalized = normalize_for_inspection(text)
    variants = (normalized.casefold(), strip_vietnamese_diacritics(normalized).casefold())
    findings = []
    for category, patterns in _PATTERNS.items():
        if any(re.search(pattern, variant, re.IGNORECASE) for variant in variants for pattern in patterns):
            findings.append(GuardrailFinding(
                category=category.value, rule_id=f"input.{category.value}", action=GuardrailAction.BLOCK,
                severity="high" if category in {C.PROMPT_INJECTION, C.JAILBREAK, C.SYSTEM_PROMPT_EXTRACTION, C.ROLE_DELIMITER_SPOOFING} else "medium",
            ))
    return findings
