"""Public schemas used by deterministic guardrails."""
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class GuardrailAction(str, Enum):
    ALLOW = "allow"
    REDACT = "redact"
    BLOCK = "block"


class InputThreatCategory(str, Enum):
    PROMPT_INJECTION = "prompt_injection"
    JAILBREAK = "jailbreak"
    SYSTEM_PROMPT_EXTRACTION = "system_prompt_extraction"
    ROLE_DELIMITER_SPOOFING = "role_delimiter_spoofing"
    SQL_INJECTION = "sql_injection"
    XSS_INJECTION = "xss_injection"
    COMMAND_INJECTION = "command_injection"
    PATH_TRAVERSAL = "path_traversal"
    TEMPLATE_INJECTION = "template_injection"


class OutputViolationCategory(str, Enum):
    SECRET_LEAK = "secret_leak"
    INTERNAL_LEAK = "internal_leak"
    PII_LEAK = "pii_leak"
    CODE_LEAK = "code_leak"
    SENSITIVE_TOPIC = "sensitive_topic"


class GuardrailFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: str
    rule_id: str
    action: GuardrailAction
    severity: Literal["low", "medium", "high", "critical"]
    matched_span: tuple[int, int] | None = None


class GuardrailResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    allowed: bool
    action: GuardrailAction
    sanitized_text: str
    findings: list[GuardrailFinding] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    rule_ids: list[str] = Field(default_factory=list)
    refusal_message: str | None = None
