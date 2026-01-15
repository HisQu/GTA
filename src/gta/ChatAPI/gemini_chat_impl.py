from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

import backoff
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

# Exceptions worth retrying on
GEMINI_RETRYABLE_EXCEPTIONS = (
    Exception, # Broad exception catch for the new SDK
)

class GeminiChatImplementation:
    """Light chat wrapper for Google Gemini using the google-genai SDK (v1.0)."""

    # ------------------------------------------------------------------
    # Construction ------------------------------------------------------
    # ------------------------------------------------------------------
    def __init__(self, api_key: str, model_name: str, prompt: str = "") -> None:
        # New SDK uses a Client instance
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.system_prompt = prompt
        # We manage history manually to allow for stateless API usage if needed
        self._history: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Internal helpers --------------------------------------------------
    # ------------------------------------------------------------------
    def _record(self, role: str, content: str) -> None:
        self._history.append(
            {"role": role, "content": content, "timestamp": datetime.now(timezone.utc).isoformat()}
        )

    def _get_sdk_history(self) -> list[types.Content]:
        """Convert internal history to SDK Content objects."""
        contents = []
        for msg in self._history:
            # Skip system messages in history as they are passed via config
            if msg["role"] == "system":
                continue
            
            # Map 'assistant' to 'model' for Gemini
            role = "model" if msg["role"] == "assistant" else "user"
            
            contents.append(types.Content(
                role=role,
                parts=[types.Part(text=msg["content"])]
            ))
        return contents

    # ------------------------------------------------------------------
    # Public API --------------------------------------------------------
    # ------------------------------------------------------------------
    @backoff.on_exception(backoff.expo, GEMINI_RETRYABLE_EXCEPTIONS, max_tries=5)
    async def send_message(self, message: str) -> str:
        """Append *message* to the chat session and return Gemini's reply."""
        self._record("user", message)
        
        # Prepare context
        contents = self._get_sdk_history()
        
        # Config for system prompt
        config = types.GenerateContentConfig(
            system_instruction=self.system_prompt if self.system_prompt else None,
            temperature=1.0
        )

        # Async generation call
        response = await self.client.aio.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config
        )
        
        reply = response.text
        self._record("assistant", reply)
        return reply

    @backoff.on_exception(backoff.expo, GEMINI_RETRYABLE_EXCEPTIONS, max_tries=5)
    async def send_payload(self, system_prompt: str, user_message: str) -> str:
        """One-off call with a temporary *system_prompt* overriding the default."""
        # For payload, we don't persist to the main chat history until after execution?
        # The original code recorded "system" and "user" to history.
        self._record("system", system_prompt)
        self._record("user", user_message)
        
        config = types.GenerateContentConfig(
            system_instruction=system_prompt if system_prompt else None,
            temperature=1.0
        )
        
        # Just send the user message as a single turn (plus system prompt)
        response = await self.client.aio.models.generate_content(
            model=self.model_name,
            contents=[types.Content(role="user", parts=[types.Part(text=user_message)])],
            config=config
        )
        
        reply = response.text
        self._record("assistant", reply)
        return reply

    # ------------------------------------------------------------------
    # History & I/O -----------------------------------------------------
    # ------------------------------------------------------------------
    def get_conversation_history(self) -> list[dict[str, Any]]:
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
        
    async def close(self) -> None:
        return

    async def aclose(self) -> None:
        await self.close()