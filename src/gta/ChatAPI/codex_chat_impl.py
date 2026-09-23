from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Optional
from google.genai import types
from datetime import datetime, timezone
from codex_harness import run_codex

logger = logging.getLogger(__name__)


class CodexChatImplementation:
    def __init__(
        self,
        *,
        model_name: str = "codex-harness",
        max_retries: int = 1,
        retry_max_wait: float = 60.0,
        prompt: str = "",
    ) -> None:
        self.model_name = model_name
        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait
        self.prompt = prompt
        self._history: list[dict[str, Any]] = []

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

    async def send_message(self, text: str) -> str:
        result = await run_codex(input = text)
        if result["status"] != "success":
            raise RuntimeError(f"Codex error for prompt {text}: {result['message']}")
        return result["output"]

    def get_conversation_history(self) -> list[dict[str, Any]]:
            """Return the in-memory message list."""
            return self._history
    
    def save_conversation_to_file(self, path: str) -> None:
        """Dump history as JSON to *path*. Creates parent dirs automatically."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self._history, fh, indent=2, ensure_ascii=False)
        logger.info("Codex conversation saved to %s", path)

    def pretty_print_conversation(self) -> None:
        """Write a simple text transcript to stdout."""
        print("\n--- Codex Conversation ---")
        for msg in self._history:
            role = msg["role"].capitalize()
            print(f"{role} ({msg['timestamp']}): {msg['content']}")
        print("--- End ---")