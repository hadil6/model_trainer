from __future__ import annotations

import logging
import time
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

    def _resolved_model(self, override: str | None = None) -> str:
        return override or self.settings.mistral_model

    def _build_headers(self) -> dict[str, str]:
        if not self.settings.mistral_api_key:
            raise ValueError("Missing MISTRAL_API_KEY. Set it in .env before calling the model.")
        return {
            "Authorization": f"Bearer {self.settings.mistral_api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint_url(self) -> str:
        endpoint = (self.settings.mistral_endpoint or "").strip()
        if not endpoint:
            raise ValueError("Missing MISTRAL_ENDPOINT. Set it in .env before calling the model.")
        return endpoint

    # ── Low-level HTTP ────────────────────────────────────────────────────────

    def _post(self, payload: dict) -> dict:
        url = self._endpoint_url()
        with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
            response = client.post(url, headers=self._build_headers(), json=payload)
            if not response.is_success:
                logger.error(
                    "LLM HTTP %d from %s — body: %s",
                    response.status_code, url, response.text[:600],
                )
            response.raise_for_status()
            return response.json()

    # ── Single-prompt call ────────────────────────────────────────────────────

    def _call_once(self, prompt: str) -> str:
        payload = {
            "model": self._resolved_model(),
            "messages": [
                {
                    "role": "system",
                    "content": "You are a data profiling analyst. Return concise and actionable summaries.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": self.settings.llm_max_tokens,
        }
        data = self._post(payload)
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("No choices returned from LLM")
        content = choices[0].get("message", {}).get("content", "").strip()
        if not content:
            raise ValueError("Empty content returned from LLM")
        return content

    def _call_with_retry(self, prompt: str) -> str:
        max_attempts = max(1, int(self.settings.llm_max_retries))
        delay = 4.0
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            self._last_retry_attempts = attempt
            try:
                return self._call_once(prompt)
            except httpx.HTTPStatusError as exc:
                last_error = exc
                wait = 60.0 + (attempt - 1) * 30.0 if exc.response.status_code == 429 else delay
                logger.warning("LLM attempt=%d status=%d — retrying in %.0fs",
                               attempt, exc.response.status_code, wait)
                if attempt < max_attempts:
                    time.sleep(wait)
                    delay = min(delay * 2, 30)
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                last_error = exc
                logger.warning("LLM attempt=%d error=%s", attempt, exc)
                if attempt < max_attempts:
                    time.sleep(delay)
                    delay = min(delay * 2, 30)

        raise last_error or ValueError("LLM call failed")

    # ── Message-based call ────────────────────────────────────────────────────

    def _call_messages_once(
        self, messages: list[dict[str, str]], model: str | None = None,
    ) -> str:
        payload = {
            "model": self._resolved_model(model),
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": self.settings.llm_max_tokens,
        }
        data = self._post(payload)
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("No choices returned from LLM")
        content = choices[0].get("message", {}).get("content", "").strip()
        if not content:
            raise ValueError("Empty content returned from LLM")
        return content

    def _call_messages_with_retry(
        self, messages: list[dict[str, str]], model: str | None = None,
    ) -> str:
        max_attempts = max(1, int(self.settings.llm_max_retries))
        delay = 4.0
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            self._last_retry_attempts = attempt
            try:
                return self._call_messages_once(messages, model)
            except httpx.HTTPStatusError as exc:
                last_error = exc
                wait = 60.0 + (attempt - 1) * 30.0 if exc.response.status_code == 429 else delay
                logger.warning("LLM messages attempt=%d status=%d — retrying in %.0fs",
                               attempt, exc.response.status_code, wait)
                if attempt < max_attempts:
                    time.sleep(wait)
                    delay = min(delay * 2, 30)
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                last_error = exc
                logger.warning("LLM messages attempt=%d error=%s", attempt, exc)
                if attempt < max_attempts:
                    time.sleep(delay)
                    delay = min(delay * 2, 30)

        raise last_error or ValueError("LLM call failed")

    # ── Public API ────────────────────────────────────────────────────────────

    def summarize(self, prompt: str) -> tuple[str, dict[str, Any]]:
        self._last_retry_attempts = 0
        summary = self._call_with_retry(prompt)
        return summary, {
            "provider": "mistral",
            "retries": max(self._last_retry_attempts - 1, 0),
            "error": None,
        }

    def generate_response(self, prompt: str) -> str:
        self._last_retry_attempts = 0
        return self._call_with_retry(prompt)

    def generate_from_messages(
        self, messages: list[dict[str, str]], model: str | None = None,
    ) -> str:
        self._last_retry_attempts = 0
        return self._call_messages_with_retry(messages, model)
