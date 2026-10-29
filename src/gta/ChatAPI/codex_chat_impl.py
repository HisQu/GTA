from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Optional
from google.genai import types
from datetime import datetime, timezone
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()
logger = logging.getLogger(__name__)

class CodexChatImplementation:
    def __init__(
        self,
        *,
        model_name: str = "",
        max_retries: int = 1,
        prompt: str = "",
        retry_max_wait: float = 11.0,
    ) -> None:
        self.model_name = model_name
        self.max_retries = max_retries
        self.prompt = prompt
        self.retry_max_wait = retry_max_wait
        self._history: list[dict[str, Any]] = []
    
    def _find_codex_cli(self) -> str:
        configured = os.environ.get("GTA_CODEX_COMMAND")

        if configured:
            path = Path(configured).expanduser().resolve()

            if not path.is_file():
                raise RuntimeError(
                    f"Configured Codex Harness CLI does not exist: {path}"
                )

            return str(path)

        cli = shutil.which("codex-harness")

        if cli:
            return cli

        raise RuntimeError(
            "codex-harness was not found. "
            "Install the Codex-Harness npm package first."
        )

    async def _run_codex(
        self,
        *,
        input: str,
        model: Optional[str] = None,
        enabledTools: Optional[list[str]] = None,
        requestPrompt: str = "",
        ) -> dict[str, str]:

        if not model:
            model = "gpt-5.6-terra"

        if enabledTools is None:
            enabledTools = []

        cli = self._find_codex_cli()

        request = {
            "input": input,
            "config": {
                "model": model,
                "enabledTools": enabledTools,
                "requestPrompt": requestPrompt,
            },
        }

        process = await asyncio.create_subprocess_exec(
            cli,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        stdout, stderr = await process.communicate(
            (json.dumps(request) + "\n").encode("utf-8")
        )

        if process.returncode != 0:
            raise RuntimeError(
                f"Codex process failed with exit code {process.returncode}: "
                f"{stderr.decode('utf-8', errors='replace')}"
            )

        raw = stdout.decode(
            "utf-8",
            errors="replace",
        ).strip()

        if not raw:
            return {
                "status": "error",
                "message": "Codex returned empty stdout.",
            }

        response = json.loads(raw)

        if response.get("status") == "success":
            return {
                "status": "success",
                "output": response.get("output", ""),
            }

        error_payload = response.get("error")

        if isinstance(error_payload, dict):
            message = error_payload.get(
                "message",
                "Unknown error",
            )
        else:
            message = response.get(
                "message",
                "Unknown error",
            )

        return {
            "status": "error",
            "message": message,
        }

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

    async def send_message(self, text: str, model: Optional[str] = None, enabledTools: Optional[list[str]] = None, requestPrompt: str = "") -> str:
        result = await self._run_codex(input = text, model = model, enabledTools = enabledTools, requestPrompt = requestPrompt)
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