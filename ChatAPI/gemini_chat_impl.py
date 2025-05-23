from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

import backoff
import google.generativeai as genai
from google.api_core import exceptions as gexc

logger = logging.getLogger(__name__)

# Exceptions worth retrying on
GEMINI_RETRYABLE_EXCEPTIONS = (
    gexc.ResourceExhausted,
    gexc.DeadlineExceeded,
    gexc.ServiceUnavailable,
    gexc.InternalServerError,
)


class GeminiChatImplementation:
    """Light chat wrapper for Google Gemini."""

    # ------------------------------------------------------------------
    # Construction ------------------------------------------------------
    # ------------------------------------------------------------------
    def __init__(self, api_key: str, model_name: str, prompt: str = "") -> None:
        genai.configure(api_key=api_key)
        self.model_name = model_name
        self.system_prompt = prompt
        self._model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=prompt or None,
        )
        self._chat_session = self._model.start_chat(history=[])
        self._history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Internal helpers --------------------------------------------------
    # ------------------------------------------------------------------
    def _record(self, role: str, content: str) -> None:
        self._history.append(
            {"role": role, "content": content, "timestamp": datetime.now(timezone.utc).isoformat()}
        )

    # ------------------------------------------------------------------
    # Public API --------------------------------------------------------
    # ------------------------------------------------------------------
    @backoff.on_exception(backoff.expo, GEMINI_RETRYABLE_EXCEPTIONS, max_tries=5)
    async def send_message(self, message: str) -> str:
        """Append *message* to the chat session and return Gemini's reply."""
        self._record("user", message)
        response = await self._chat_session.send_message_async(message)
        self._record("assistant", response.text)
        return response.text

    @backoff.on_exception(backoff.expo, GEMINI_RETRYABLE_EXCEPTIONS, max_tries=5)
    async def send_payload(self, system_prompt: str, user_message: str) -> str:
        """One-off call with a temporary *system_prompt* overriding the default."""
        temp_model = genai.GenerativeModel(
            model_name=self.model_name, system_instruction=system_prompt or None
        )
        self._record("system", system_prompt)
        self._record("user", user_message)
        response = await temp_model.generate_content_async(user_message)
        self._record("assistant", response.text)
        return response.text

    # ------------------------------------------------------------------
    # History & I/O -----------------------------------------------------
    # ------------------------------------------------------------------
    def get_conversation_history(self) -> List[Dict[str, Any]]:
        """Return the in-memory message list."""
        return self._history

    def save_conversation_to_file(self, path: str) -> None:
        """Dump history as JSON to *path*. Creates parent dirs automatically."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self._history, fh, indent=2, ensure_ascii=False)
        logger.info("Gemini conversation saved to %s", path)

    def pretty_print_conversation(self) -> None:
        """Write a simple text transcript to stdout."""
        print("\n--- Gemini Conversation ---")
        for msg in self._history:
            role = msg["role"].capitalize()
            print(f"{role} ({msg['timestamp']}): {msg['content']}")
        print("--- End ---")
