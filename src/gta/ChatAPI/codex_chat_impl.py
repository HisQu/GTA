from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Optional
from pathlib import Path
from google.genai import types
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


class CodexChatImplementation:
    def __init__(
        self,
        *,
        command: list[str],
        model_name: str = "codex-harness",
        max_retries: int = 1,
        retry_max_wait: float = 60.0,
        prompt: str = "",
    ) -> None:
        self.command = command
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
        request = {
            "input": text,
            "config": {
                "model": self.model_name,
                "requestPrompt": self.prompt,
            },
        }

        TARGET_REPO_DIR = Path(__file__).resolve().parents[4]/"Codex-Harness"

        process = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(TARGET_REPO_DIR),
        )

        stdout, stderr = await process.communicate(
            (json.dumps(request) + "\n").encode("utf-8")
        )

        if process.returncode != 0:
            raise RuntimeError( 
                f"Codex process failed with exit code {process.returncode}: "
                f"{stderr.decode('utf-8', errors='replace')}"
            )

        raw = stdout.decode("utf-8", errors="replace").strip()
        if not raw:
            raise RuntimeError("Codex returned empty stdout.")

        response = json.loads(raw)

        if response.get("status") == "success":
            return response["output"]

        if response.get("status") == "error":
            error = response.get("error", {})
            raise RuntimeError(f"{error.get('code')}: {error.get('message')}")

        raise RuntimeError("Invalid CodexResponse received.")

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