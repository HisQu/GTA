from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

import backoff
from openai import AsyncOpenAI, RateLimitError

logger = logging.getLogger(__name__)


class OpenAIChatImplementation:
    """Light-weight wrapper for plain chat completion calls via OpenAI’s async SDK."""

    def __init__(self, api_key: str, model_name: str, prompt: str = "", *, auto_close: bool = True) -> None:
        """
        auto_close:
            If True (recommended for short-lived clients / unit tests), the underlying HTTP client
            is closed after each request. This prevents ResourceWarnings and 'Event loop is closed'
            errors under unittest.IsolatedAsyncioTestCase on Windows.
            If False (recommended for long-lived services), you MUST call await close().
        """
        self.client: Optional[AsyncOpenAI] = AsyncOpenAI(api_key=api_key)
        self.model_name = model_name
        self.system_prompt = prompt
        self.history: list[dict[str, Any]] = []
        self._closed = False
        self._auto_close = auto_close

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

    @backoff.on_exception(backoff.expo, RateLimitError)
    async def send_message(self, message: str) -> str:
        """Send *message* using the preset system prompt and return the assistant’s reply."""
        self._ensure_open()
        self._record("user", message)

        try:
            resp = await self.client.chat.completions.create(  # type: ignore[union-attr]
                model=self.model_name,
                messages=self._make_messages(message),
            )
            reply = resp.choices[0].message.content or ""
            self._record("assistant", reply)
            return reply
        finally:
            if self._auto_close:
                await self.close()

    @backoff.on_exception(backoff.expo, RateLimitError)
    async def send_payload(self, system_prompt: str, user_message: str) -> str:
        """Send a one-off *system_prompt* + *user_message*, bypassing the default prompt."""
        self._ensure_open()
        self._record("system", system_prompt)
        self._record("user", user_message)

        try:
            resp = await self.client.chat.completions.create(  # type: ignore[union-attr]
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            )
            reply = resp.choices[0].message.content or ""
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
