"""Shared text-generation contract and provider adapters."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import Protocol, TypeVar

_LOGGER = logging.getLogger(__name__)
_T = TypeVar("_T")
_TRANSIENT_STATUS_CODES = {429, 502, 503, 504}
_TRANSIENT_MARKERS = (
    "503",
    "429",
    "502",
    "504",
    "unavailable",
    "resource_exhausted",
    "rate limit",
    "overloaded",
    "high demand",
    "timed out",
    "timeout",
    "temporarily",
)


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    for attr in ("status_code", "code"):
        status = getattr(exc, attr, None)
        if isinstance(status, int) and status in _TRANSIENT_STATUS_CODES:
            return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) in _TRANSIENT_STATUS_CODES:
        return True
    message = str(exc).casefold()
    return any(marker in message for marker in _TRANSIENT_MARKERS)


def _call_with_retry(
    fn: Callable[[], _T],
    *,
    max_retries: int = 2,
    base_delay: float = 1.0,
) -> _T:
    """Retry transient provider failures with exponential backoff and small jitter."""
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not _is_transient_error(exc):
                raise
            delay = base_delay * (2**attempt) + random.uniform(0.0, 0.25)
            _LOGGER.warning(
                "Transient LLM error (%s); retrying in %.2fs (%d/%d)",
                type(exc).__name__,
                delay,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)
            attempt += 1


class TextGenerator(Protocol):
    def generate(self, prompt: str, *, max_tokens: int, timeout_seconds: float) -> str:
        ...


class OpenAITextGenerator:
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str | None = None,
        response_format: dict | None = None,
        max_retries: int = 2,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url or None,
            max_retries=max_retries,
        )
        self.response_format = response_format

    def generate(self, prompt: str, *, max_tokens: int, timeout_seconds: float) -> str:
        request = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "timeout": timeout_seconds,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.response_format is not None:
            request["response_format"] = self.response_format
        response = self.client.chat.completions.create(**request)
        return (response.choices[0].message.content or "").strip()


class GroqTextGenerator:
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        timeout_seconds: float = 5.0,
        base_url: str | None = None,
        response_format: dict | None = None,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ValueError("GROQ_API_KEY is required to use GroqTextGenerator")

        from groq import Groq

        self.model = model
        groq_kwargs = {"api_key": api_key}
        if base_url:
            groq_kwargs["base_url"] = base_url
        self.client = Groq(**groq_kwargs)
        self.timeout_seconds = timeout_seconds
        self.response_format = response_format
        self.max_retries = max_retries

    def generate(self, prompt: str, *, max_tokens: int, timeout_seconds: float) -> str:
        request = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "timeout": timeout_seconds if timeout_seconds is not None else self.timeout_seconds,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.response_format is not None:
            request["response_format"] = self.response_format
            request["reasoning_format"] = "hidden"
        response = _call_with_retry(
            lambda: self.client.chat.completions.create(**request),
            max_retries=self.max_retries,
        )
        return (response.choices[0].message.content or "").strip()


class GeminiTextGenerator:
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout_seconds: float = 5.0,
        response_mime_type: str | None = None,
        max_retries: int = 2,
    ) -> None:
        from google import genai

        self._genai = genai
        options = {"timeout": int(timeout_seconds * 1000)}
        if base_url:
            options["base_url"] = base_url
        self.client = genai.Client(api_key=api_key, http_options=genai.types.HttpOptions(**options))
        self.model = model.split("/", 1)[-1]
        self.response_mime_type = response_mime_type
        self.max_retries = max_retries

    def generate(self, prompt: str, *, max_tokens: int, timeout_seconds: float) -> str:
        config = {
            "max_output_tokens": max_tokens,
            "temperature": 0,
        }
        if self.response_mime_type:
            config["response_mime_type"] = self.response_mime_type
        response = _call_with_retry(
            lambda: self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=self._genai.types.GenerateContentConfig(**config),
            ),
            max_retries=self.max_retries,
        )
        return (response.text or "").strip()
