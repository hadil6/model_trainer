from __future__ import annotations

import logging
from typing import Any

import httpx

from app.core.config import Settings

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._last_retry_attempts = 0

    @property
    def last_retry_attempts(self) -> int:
        return self._last_retry_attempts

    def _call_openrouter_once(self, prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.openrouter_model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a data profiling analyst. Return concise and actionable summaries.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }

        with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
            response = client.post(
                f"{self.settings.openrouter_base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        choices = data.get("choices") or []
        if not choices:
            raise ValueError("No choices returned from OpenRouter")

        content = choices[0].get("message", {}).get("content", "").strip()
        if not content:
            raise ValueError("Empty content returned from OpenRouter")

        return content

    def _call_openrouter_with_retry(self, prompt: str) -> str:
        max_attempts = max(1, int(self.settings.llm_max_retries))
        delay_seconds = 0.5
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            self._last_retry_attempts = attempt
            try:
                return self._call_openrouter_once(prompt)
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                last_error = exc
                logger.warning("OpenRouter attempt failed attempt=%d error=%s", attempt, exc)
                if attempt < max_attempts:
                    import time

                    time.sleep(delay_seconds)
                    delay_seconds = min(delay_seconds * 2, 4)

        if last_error:
            raise last_error
        raise ValueError("OpenRouter call failed without explicit exception")

    def summarize(self, prompt: str, fallback_text: str) -> tuple[str, dict[str, Any]]:
        self._last_retry_attempts = 0

        if not self.settings.openrouter_api_key:
            logger.warning("OpenRouter API key missing; fallback summary used")
            return fallback_text, {"provider": "fallback", "retries": 0, "error": "missing_api_key"}

        try:
            summary = self._call_openrouter_with_retry(prompt)
            return summary, {"provider": "openrouter", "retries": max(self._last_retry_attempts - 1, 0), "error": None}
        except Exception as exc:
            logger.exception("OpenRouter summary failed")
            return fallback_text, {
                "provider": "fallback",
                "retries": max(self._last_retry_attempts - 1, 0),
                "error": str(exc),
            }
