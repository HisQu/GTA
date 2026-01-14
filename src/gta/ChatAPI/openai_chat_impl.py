from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

import backoff
from openai import AsyncOpenAI, RateLimitError

logger = logging.getLogger(__name__)


class OpenAIChatImplementation:
    """Light-weight wrapper for plain chat completion calls via OpenAI’s async SDK."""

    def __init__(self, api_key: str, model_name: str, prompt: str = "") -> None:
        """Create a chat helper bound to *model_name* and an optional system *prompt*."""
        self.client = AsyncOpenAI(api_key=api_key)
        self.model_name = model_name
        self.system_prompt = prompt
        self.history: list[dict[str, Any]] = []
        if prompt:
            self.history.append({"role": "system", "content": prompt})

    # ------------------------------------------------------------------
    # Messaging ---------------------------------------------------------
    # ------------------------------------------------------------------
    def _now(self) -> str:  # Minor helper for ISO timestamps
        return datetime.now(timezone.utc).isoformat()

    def _record(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content, "timestamp": self._now()})

    def _make_messages(self, user_text: str) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        # Re-construct context from history or just prompt + user?
        # Standard chat implementations usually send the full history + new message.
        # Your previous code sent prompt + user_text only (stateless per turn?). 
        # If you want memory, you should include self.history.
        # Below assumes we want to send the Accumulated History:
        
        # NOTE: To strictly match your previous implementation behavior (which seemed to imply 
        # persistent history for the record, but only sent prompt + current msg to API):
        if self.system_prompt:
             msgs.append({"role": "system", "content": self.system_prompt})
             
        # If you want full conversation history context, uncomment the next lines:
        # for item in self.history:
        #     if item['role'] != 'system': # Avoid duping system
        #         msgs.append({"role": item['role'], "content": item['content']})
        
        # But based on your previous snippet, you were sending just the prompt + current message:
        msgs.append({"role": "user", "content": user_text})
        return msgs

    @backoff.on_exception(backoff.expo, RateLimitError)
    async def send_message(self, message: str) -> str:
        """Send *message* using the preset system prompt and return the assistant’s reply."""
        self._record("user", message)
        resp = await self.client.chat.completions.create(
            model=self.model_name, messages=self._make_messages(message)
        )
        reply = resp.choices[0].message.content or ""
        self._record("assistant", reply)
        return reply

    @backoff.on_exception(backoff.expo, RateLimitError)
    async def send_payload(self, system_prompt: str, user_message: str) -> str:
        """Send a one-off *system_prompt* + *user_message*, bypassing the default prompt."""
        # Record exactly what was sent
        self._record("system", system_prompt)
        self._record("user", user_message)
        resp = await self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        )
        reply = resp.choices[0].message.content or ""
        self._record("assistant", reply)
        return reply

    # ------------------------------------------------------------------
    # History & persistence --------------------------------------------
    # ------------------------------------------------------------------
    def get_conversation_history(self) -> list[dict[str, Any]]:
        """Return the full in-memory transcript."""
        return self.history

    def save_conversation_to_file(self, path: str) -> None:
        """Dump the conversation history to *path* as prettified JSON."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.history, fh, ensure_ascii=False, indent=2)
        logger.info("Conversation saved to %s", path)

    def pretty_print_conversation(self) -> None:
        """Print a readable view of the transcript to stdout."""
        print("\n--- OpenAI Conversation ---")
        for msg in self.history:
            role = msg.get("role", "?").capitalize()
            ts = msg.get("timestamp", "")
            print(f"{role} {f'({ts})' if ts else ''}: {msg.get('content', '')}")
        print("--- End ---\n")
        