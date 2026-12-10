"""Configuration for guardrail checks."""
import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class GuardrailConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    enable_input_guardrail: bool = True
    enable_output_guardrail: bool = True
    redact_pii: bool = True
    block_code_output: bool = True
    block_sensitive_topics: bool = True
    check_prior_messages: bool = True
    extra_sensitive_keywords: tuple[str, ...] = ()
    llm_enabled: bool = False
    llm_provider: Literal["groq", "genai", "openai"] = "groq"
    llm_model: str | None = None
    llm_timeout_seconds: float = Field(default=5.0, gt=0.0)
    llm_min_confidence: float = Field(default=0.80, ge=0.0, le=1.0)
    llm_fail_mode: Literal["open", "closed"] = "open"
    llm_check_input: bool = True
    llm_check_output: bool = True

    @classmethod
    def from_environment(cls) -> "GuardrailConfig":
        fields = {
            "GUARDRAILS_ENABLED": "enabled",
            "GUARDRAILS_INPUT_ENABLED": "enable_input_guardrail",
            "GUARDRAILS_OUTPUT_ENABLED": "enable_output_guardrail",
            "GUARDRAILS_REDACT_PII": "redact_pii",
            "GUARDRAILS_BLOCK_CODE_OUTPUT": "block_code_output",
            "GUARDRAILS_BLOCK_SENSITIVE_TOPICS": "block_sensitive_topics",
            "GUARDRAILS_CHECK_PRIOR_MESSAGES": "check_prior_messages",
            "GUARDRAILS_LLM_ENABLED": "llm_enabled",
            "GUARDRAILS_LLM_CHECK_INPUT": "llm_check_input",
            "GUARDRAILS_LLM_CHECK_OUTPUT": "llm_check_output",
        }
        values = {}
        for env, field in fields.items():
            if env in os.environ:
                value = os.environ[env].strip().casefold()
                if value in {"1", "true", "yes", "on"}:
                    values[field] = True
                elif value in {"0", "false", "no", "off"}:
                    values[field] = False
                else:
                    raise ValueError(f"Invalid boolean value for {env}")
        if "GUARDRAILS_EXTRA_SENSITIVE_KEYWORDS" in os.environ:
            values["extra_sensitive_keywords"] = tuple(
                part.strip() for part in os.environ["GUARDRAILS_EXTRA_SENSITIVE_KEYWORDS"].split(",") if part.strip()
            )
        if "GUARDRAILS_LLM_PROVIDER" in os.environ:
            provider = os.environ["GUARDRAILS_LLM_PROVIDER"].strip().casefold()
            if provider in {"gemini", "google"}:
                provider = "genai"
            if provider not in {"groq", "genai", "openai"}:
                raise ValueError("Invalid GUARDRAILS_LLM_PROVIDER")
            values["llm_provider"] = provider
        if "GUARDRAILS_LLM_FAIL_MODE" in os.environ:
            mode = os.environ["GUARDRAILS_LLM_FAIL_MODE"].strip().casefold()
            if mode not in {"open", "closed"}:
                raise ValueError("Invalid GUARDRAILS_LLM_FAIL_MODE")
            values["llm_fail_mode"] = mode
        if "GUARDRAILS_LLM_MODEL" in os.environ:
            values["llm_model"] = os.environ["GUARDRAILS_LLM_MODEL"].strip() or None
        for env, field in (
            ("GUARDRAILS_LLM_TIMEOUT_SECONDS", "llm_timeout_seconds"),
            ("GUARDRAILS_LLM_MIN_CONFIDENCE", "llm_min_confidence"),
        ):
            if env in os.environ and os.environ[env].strip():
                values[field] = os.environ[env].strip()
        return cls(**values)
