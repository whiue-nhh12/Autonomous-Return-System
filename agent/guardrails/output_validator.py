"""Output validation facade with block-before-redact precedence."""
import logging

from observability.events import log_event

from .config import GuardrailConfig
from .llm_moderator import LLMGuardrailModerator
from .rules.content_safety import detect_code_leak, detect_sensitive_topics
from .rules.pii_and_secrets import detect_secrets_and_internal_leaks, redact_pii
from .schemas import GuardrailAction, GuardrailResult

logger = logging.getLogger(__name__)


class OutputGuardrail:
    """Block unsafe output and redact supported personal information."""

    def __init__(
        self,
        config: GuardrailConfig | None = None,
        *,
        moderator: LLMGuardrailModerator | None = None,
    ):
        self.config = config or GuardrailConfig()
        self.moderator = moderator
        if self.moderator is None and self.config.llm_enabled:
            self.moderator = LLMGuardrailModerator.from_config(self.config)

    def validate(self, text: str, *, language: str = "vi") -> GuardrailResult:
        """Return a safe output result and log only rule metadata."""
        if not (self.config.enabled and self.config.enable_output_guardrail):
            return GuardrailResult(allowed=True, action=GuardrailAction.ALLOW, sanitized_text=text)
        findings = detect_secrets_and_internal_leaks(text)
        if self.config.block_code_output:
            findings.extend(detect_code_leak(text))
        if self.config.block_sensitive_topics:
            findings.extend(detect_sensitive_topics(text, extra_keywords=self.config.extra_sensitive_keywords))
        if not findings and self.moderator is not None and self.config.llm_check_output:
            findings = self.moderator.moderate_output(text)
        if findings:
            categories = list(dict.fromkeys(item.category for item in findings))
            rules = list(dict.fromkeys(item.rule_id for item in findings))
            log_event(logger, "guardrail.output.blocked", level=logging.WARNING, categories=categories, rule_ids=rules)
            refusal = "I can't provide that content." if language.casefold().startswith("en") else "Xin lỗi, tôi không thể cung cấp nội dung này."
            return GuardrailResult(allowed=False, action=GuardrailAction.BLOCK, sanitized_text=refusal, findings=findings, categories=categories, rule_ids=rules, refusal_message=refusal)
        if self.config.redact_pii:
            sanitized, pii = redact_pii(text)
            if pii:
                categories = list(dict.fromkeys(item.category for item in pii))
                rules = list(dict.fromkeys(item.rule_id for item in pii))
                log_event(logger, "guardrail.output.redacted", level=logging.INFO, categories=categories, rule_ids=rules)
                return GuardrailResult(allowed=True, action=GuardrailAction.REDACT, sanitized_text=sanitized, findings=pii, categories=categories, rule_ids=rules)
        return GuardrailResult(allowed=True, action=GuardrailAction.ALLOW, sanitized_text=text)
