"""Input validation facade and privacy-safe audit logging."""
import logging
from collections.abc import Sequence

from observability.events import log_event

from .config import GuardrailConfig
from .llm_moderator import LLMGuardrailModerator
from .rules.injection import detect_input_threats
from .schemas import GuardrailAction, GuardrailResult

logger = logging.getLogger(__name__)


class InputGuardrail:
    """Check a user message and recent context for injection patterns."""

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

    def validate(self, message: str, *, language: str = "vi", prior_messages: Sequence[str] = ()) -> GuardrailResult:
        """Return an allow or localized block decision."""
        if not (self.config.enabled and self.config.enable_input_guardrail):
            return GuardrailResult(allowed=True, action=GuardrailAction.ALLOW, sanitized_text=message)
        inspected = [message]
        if self.config.check_prior_messages:
            inspected.extend(prior_messages)
            if prior_messages:
                inspected.append(" ".join((*prior_messages, message)))
        findings = []
        seen = set()
        for value in inspected:
            for finding in detect_input_threats(value):
                key = (finding.category, finding.rule_id)
                if key not in seen:
                    seen.add(key)
                    findings.append(finding)
        if not findings and self.moderator is not None and self.config.llm_check_input:
            findings = self.moderator.moderate_input(
                message,
                prior_messages=prior_messages if self.config.check_prior_messages else (),
            )
        if not findings:
            return GuardrailResult(allowed=True, action=GuardrailAction.ALLOW, sanitized_text=message)
        categories = list(dict.fromkeys(item.category for item in findings))
        rule_ids = list(dict.fromkeys(item.rule_id for item in findings))
        log_event(logger, "guardrail.input.blocked", level=logging.WARNING, categories=categories, rule_ids=rule_ids, action="block")
        refusal = "I can't help with that request." if language.casefold().startswith("en") else "Xin lỗi, tôi không thể hỗ trợ yêu cầu này."
        return GuardrailResult(allowed=False, action=GuardrailAction.BLOCK, sanitized_text="", findings=findings, categories=categories, rule_ids=rule_ids, refusal_message=refusal)
