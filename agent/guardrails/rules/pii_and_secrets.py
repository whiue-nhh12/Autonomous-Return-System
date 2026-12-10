"""Secret and personal information detection and redaction."""
import re

from ..schemas import GuardrailAction, GuardrailFinding
from ..schemas import OutputViolationCategory as C

_SECRETS = [
    r"\bsk-[A-Za-z0-9_-]{16,}\b", r"\bAIza[0-9A-Za-z_-]{20,}\b", r"\bgsk_[A-Za-z0-9_-]{16,}\b",
    r"\bgh[pousr]_[A-Za-z0-9]{20,}\b", r"\bAKIA[0-9A-Z]{16}\b", r"\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*",
    r"\bBearer\s+[A-Za-z0-9._~+/-]{12,}", r"\b(?:postgresql|postgres|mysql|mongodb|redis|neo4j)://[^\s:/]+:[^\s@]+@[^\s]+",
]
_INTERNAL = [r"Traceback \(most recent call last\):", r"\bC:\\(?:Users|CodeProjects)\\[^\s]+", r"/(?:app|home|etc)/[^\s]+"]


def _finding(category: C, rule: str, action: GuardrailAction, severity: str, span=None) -> GuardrailFinding:
    return GuardrailFinding(category=category.value, rule_id=rule, action=action, severity=severity, matched_span=span)


def detect_secrets_and_internal_leaks(text: str) -> list[GuardrailFinding]:
    """Find credential patterns and internal execution details."""
    result = []
    for pattern in _SECRETS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            result.append(_finding(C.SECRET_LEAK, "output.secret", GuardrailAction.BLOCK, "critical", match.span()))
    for pattern in _INTERNAL:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            result.append(_finding(C.INTERNAL_LEAK, "output.internal", GuardrailAction.BLOCK, "high", match.span()))
    return result


def is_valid_luhn(digits: str) -> bool:
    """Return whether digits pass the Luhn checksum."""
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, list[GuardrailFinding]]:
    """Redact detected PII, returning sanitized text and 1-to-1 metadata."""
    candidates: list[tuple[int, int, str, GuardrailFinding]] = []

    def add(match, token, rule, severity="medium", span=None):
        actual_span = span or match.span()
        finding = _finding(C.PII_LEAK, f"output.pii.{rule}", GuardrailAction.REDACT, severity, actual_span)
        candidates.append((*actual_span, token, finding))

    for match in re.finditer(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", text, re.IGNORECASE):
        add(match, "[REDACTED_EMAIL]", "email")
    for pattern, token, rule in [
        (r"\b(?:cccd|cmnd|căn cước|can cuoc)\D{0,20}(\d{9}|\d{12})\b", "[REDACTED_ID]", "id"),
        (r"\b(?:stk|số tài khoản|so tai khoan|tài khoản ngân hàng|tai khoan ngan hang|iban)\D{0,24}(\d{8,20})\b", "[REDACTED_BANK_ACCOUNT]", "bank_account"),
    ]:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            add(match, token, rule, span=match.span(1))
    # Protect contextual spans and structured identifiers from phone matching.
    protected = [item[:2] for item in candidates]
    protected.extend(
        match.span()
        for match in re.finditer(
            r"(?<![0-9a-f])[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?![0-9a-f])",
            text,
            re.IGNORECASE,
        )
    )
    non_phone_prefix = re.compile(
        r"(?:(?:ORD|RET|TRK|SHP|TXN|INV)-(?:\d{4}-)?|"
        r"(?:tracking(?:_number|\s*(?:number|no|id|#))?|"
        r"mã\s+vận\s+đơn|ma\s+van\s+don|vận\s+đơn|van\s+don|"
        r"transaction(?:_id|\s*id)?|mã\s+giao\s+dịch|ma\s+giao\s+dich|"
        r"payment(?:_id|\s*id)?|order(?:_id|_number|\s*(?:id|no|#))?|"
        r"mã\s+đơn|ma\s+don)\s*[:#=-]?\s*)$",
        re.IGNORECASE,
    )
    bare_vn_phone = re.compile(r"^(?:0[235789]\d{8,9}|84[35789]\d{8})$")
    for match in re.finditer(r"(?<![\w])(?:\+?\d[\d ()-]{7,}\d)(?![\w])", text):
        raw_match = match.group()
        digits = re.sub(r"\D", "", raw_match)
        prefix = text[max(0, match.start() - 32):match.start()]
        overlaps_protected = any(match.start() < end and match.end() > start for start, end in protected)
        is_bare_digits = raw_match.isdigit()
        looks_like_phone = (not is_bare_digits) or bool(bare_vn_phone.match(digits))
        if (
            9 <= len(digits) <= 15
            and looks_like_phone
            and not is_valid_luhn(digits)
            and not overlaps_protected
            and not non_phone_prefix.search(prefix)
        ):
            add(match, "[REDACTED_PHONE]", "phone")
    for match in re.finditer(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)", text):
        digits = re.sub(r"\D", "", match.group())
        overlaps_protected = any(match.start() < end and match.end() > start for start, end in protected)
        if is_valid_luhn(digits) and not overlaps_protected:
            add(match, "[REDACTED_CARD]", "card", "high")
    chosen: list[tuple[int, int, str, GuardrailFinding]] = []
    for candidate in sorted(candidates, key=lambda item: (item[0], -(item[1] - item[0]))):
        if not chosen or candidate[0] >= chosen[-1][1]:
            chosen.append(candidate)
    result = text
    for start, end, token, _ in reversed(chosen):
        result = result[:start] + token + result[end:]
    return result, [item[3] for item in chosen]
