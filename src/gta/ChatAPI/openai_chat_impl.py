from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

import backoff
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

from gta.provider_errors import ProviderRequestTimeoutError

logger = logging.getLogger(__name__)

# All transient OpenAI errors worth retrying automatically.
_OPENAI_RETRYABLE = (
    RateLimitError,
    InternalServerError,
    APIConnectionError,
)


def _log_openai_backoff(details: dict) -> None:
    logger.warning(
        "OpenAI transient error (attempt %d, %.1fs elapsed): %s — retrying in %.1fs",
        details["tries"],
        details["elapsed"],
        details.get("exception"),
        details["wait"],
    )


class OpenAIChatImplementation:
    """Light-weight wrapper for plain chat completion calls via OpenAI's async SDK."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        prompt: str = "",
        *,
        base_url: Optional[str] = None,
        client_max_retries: int | None = None,
        timeout: float | None = None,
        auto_close: bool = True,
        max_retries: int = 5,
        retry_max_wait: float = 60.0,
        completion_params: Optional[dict[str, Any]] = None,
        provider_name: str = "OpenAI",
    ) -> None:
        """
        auto_close:
            If True (recommended for short-lived clients / unit tests), the underlying HTTP client
            is closed after each request. This prevents ResourceWarnings and 'Event loop is closed'
            errors under unittest.IsolatedAsyncioTestCase on Windows.
            If False (recommended for long-lived services), you MUST call await close().
        max_retries:
            Maximum total number of attempts (initial attempt + retries).
            E.g. ``5`` means 1 initial call and up to 4 automatic retries.
        retry_max_wait:
            Maximum seconds to wait between consecutive retry attempts.
        """
        client_kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        if client_max_retries is not None:
            client_kwargs["max_retries"] = client_max_retries
        if timeout is not None:
            client_kwargs["timeout"] = timeout
        self.client: Optional[AsyncOpenAI] = AsyncOpenAI(**client_kwargs)
        self.model_name = model_name
        self.system_prompt = prompt
        self.history: list[dict[str, Any]] = []
        self._closed = False
        self._auto_close = auto_close
        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait
        self.completion_params = completion_params or {}
        self.provider_name = provider_name
        self.timeout = timeout

        if prompt:
            self.history.append({"role": "system", "content": prompt})

    # ------------------------------------------------------------------
    # Context manager ---------------------------------------------------
    # ------------------------------------------------------------------
    async def __aenter__(self) -> "OpenAIChatImplementation":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def aclose(self) -> None:
        await self.close()

    async def close(self) -> None:
        """Deterministically closes the underlying HTTP client."""
        if self._closed:
            return
        self._closed = True
        if self.client is not None:
            try:
                await self.client.close()
            finally:
                self.client = None
        logger.debug("OpenAIChatImplementation closed.")

    # ------------------------------------------------------------------
    # Messaging ---------------------------------------------------------
    # ------------------------------------------------------------------
    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _record(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content, "timestamp": self._now()})

    def _make_messages(self, user_text: str) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": user_text})
        return msgs

    def _ensure_open(self) -> None:
        if self._closed or self.client is None:
            raise RuntimeError("OpenAIChatImplementation is closed. Create a new instance or use it as an async context manager.")

    async def send_message(self, message: str) -> str:
        """Send *message* using the preset system prompt and return the assistant's reply."""
        self._ensure_open()
        messages = self._make_messages(message)

        @backoff.on_exception(
            backoff.expo,
            _OPENAI_RETRYABLE,
            max_tries=self.max_retries,
            max_value=self.retry_max_wait,
            on_backoff=_log_openai_backoff,
        )
        async def _call() -> Any:
            try:
                return await self.client.chat.completions.create(  # type: ignore[union-attr]
                    model=self.model_name,
                    messages=messages,
                    **self.completion_params,
                )
            except APITimeoutError as exc:
                raise ProviderRequestTimeoutError(
                    provider=self.provider_name,
                    model=self.model_name,
                    timeout_seconds=float(self.timeout or 0),
                ) from exc

        try:
            resp = await _call()
            reply = resp.choices[0].message.content or ""
            # Record to history only after a successful call to avoid duplicates.
            self._record("user", message)
            self._record("assistant", reply)
            return reply
        finally:
            if self._auto_close:
                await self.close()

    async def send_payload(self, system_prompt: str, user_message: str) -> str:
        """Send a one-off *system_prompt* + *user_message*, bypassing the default prompt."""
        self._ensure_open()
        api_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        @backoff.on_exception(
            backoff.expo,
            _OPENAI_RETRYABLE,
            max_tries=self.max_retries,
            max_value=self.retry_max_wait,
            on_backoff=_log_openai_backoff,
        )
        async def _call() -> Any:
            try:
                return await self.client.chat.completions.create(  # type: ignore[union-attr]
                    model=self.model_name,
                    messages=api_messages,
                    **self.completion_params,
                )
            except APITimeoutError as exc:
                raise ProviderRequestTimeoutError(
                    provider=self.provider_name,
                    model=self.model_name,
                    timeout_seconds=float(self.timeout or 0),
                ) from exc

        try:
            resp = await _call()
            reply = resp.choices[0].message.content or ""
            # Record to history only after a successful call to avoid duplicates.
            self._record("system", system_prompt)
            self._record("user", user_message)
            self._record("assistant", reply)
            return reply
        finally:
            if self._auto_close:
                await self.close()

    # ------------------------------------------------------------------
    # History & persistence --------------------------------------------
    # ------------------------------------------------------------------
    def get_conversation_history(self) -> list[dict[str, Any]]:
        return self.history

    def save_conversation_to_file(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.history, fh, ensure_ascii=False, indent=2)
        logger.info("Conversation saved to %s", path)

    def pretty_print_conversation(self) -> None:
        print("\n--- OpenAI Conversation ---")
        for msg in self.history:
            role = msg.get("role", "?").capitalize()
            ts = msg.get("timestamp", "")
            print(f"{role} {f'({ts})' if ts else ''}: {msg.get('content', '')}")
        print("--- End ---\n")
