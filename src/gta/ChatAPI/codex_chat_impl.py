from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class CodexChatImplementation:
    def __init__(
        self,
        *,
        command: list[str],
        model_name: str = "codex",
        max_retries: int = 1,
        retry_max_wait: float = 60.0,
        prompt: str = "",
    ) -> None:
        self.command = command
        self.model_name = model_name
        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait
        self.prompt = prompt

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