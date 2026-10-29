from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from gta.AssistantAPI.run_result import RunResult


class CodexAssistantImplementation:
    """Assistant adapter backed by the Codex-Harness CLI."""

    def __init__(
        self,
        *,
        command: str | Sequence[str],
        model_name: str,
        assistant_id: Optional[str] = None,
        max_retries: int = 1,
        retry_max_wait: float = 60.0,
    ) -> None:
        self.command = (
            tuple(command)
            if not isinstance(command, str)
            else tuple(command.split())
        )

        if not self.command:
            raise ValueError("Codex command must not be empty.")

        self.local_assistant_id = (
            assistant_id
            or f"local_codex_asst_{uuid.uuid4().hex}"
        )

        self.current_model_name = model_name
        self.system_instruction: Optional[str] = None
        self.thread_id: Optional[str] = None
        self.history: dict[str, list[dict[str, Any]]] = {}
        self.last_run: Optional[RunResult] = None

        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait

    async def initialize(self) -> None:
        """Local Codex assistants have no remote state to load."""
        return None

    async def create_assistant(
        self,
        name: str,
        instructions: str,
        model: str,
    ) -> tuple[dict[str, Any], str]:
        self.system_instruction = instructions
        self.current_model_name = model

        thread_id = await self.create_thread()

        return (
            {
                "id": self.local_assistant_id,
                "name": name,
                "instructions": instructions,
                "model": model,
                "object": "codex-cli_assistant_config",
            },
            thread_id,
        )

    async def create_thread(self) -> str:
        thread_id = str(uuid.uuid4())
        self.history[thread_id] = []
        self.thread_id = thread_id
        return thread_id

    async def delete_thread(self, thread_id: str) -> bool:
        existed = self.history.pop(thread_id, None) is not None

        if self.thread_id == thread_id:
            self.thread_id = None

        return existed

    async def submit_message_to_assistant(
        self,
        message_content: str,
        thread_id: Optional[str] = None,
        ) -> RunResult:
        active_thread_id = thread_id or self.thread_id

        if not active_thread_id:
            raise ValueError("No active thread.")

        response = await self._send(message_content)

        self._log_message(
            active_thread_id,
            "user",
            message_content,
        )
        self._log_message(
            active_thread_id,
            "assistant",
            response,
        )

        self.last_run = RunResult(
            id=str(uuid.uuid4()),
            status="completed",
            model=self.current_model_name,
        )

        return self.last_run

    async def wait_on_run(
        self,
        run: RunResult,
        thread_id: Optional[str] = None,
    ) -> RunResult:
        # Codex-Harness CLI already waits for the response.
        return run

    async def _send(self, text: str) -> str:
        request = {
            "input": text,
            "config": {
                "model": self.current_model_name,
                "requestPrompt": self.system_instruction or "",
            },
        }

        process = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        stdout, stderr = await process.communicate(
            (json.dumps(request) + "\n").encode("utf-8")
        )

        if process.returncode != 0:
            detail = stderr.decode(
                "utf-8",
                errors="replace",
            ).strip()

            raise RuntimeError(
                f"Codex process failed with exit code "
                f"{process.returncode}: {detail}"
            )

        raw = stdout.decode(
            "utf-8",
            errors="replace",
        ).strip()

        if not raw:
            raise RuntimeError("Codex returned empty stdout.")

        try:
            response = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Codex returned invalid JSON."
            ) from exc

        if response.get("status") == "success":
            return str(response.get("output", ""))

        if response.get("status") == "error":
            error = response.get("error") or {}

            raise RuntimeError(
                f"{error.get('code', 'CODEX_ERROR')}: "
                f"{error.get('message', 'Unknown error')}"
            )

        raise RuntimeError(
            "Invalid Codex response received."
        )

    def _log_message(
        self,
        thread_id: str,
        role: str,
        content: str,
    ) -> None:
        self.history.setdefault(
            thread_id,
            [],
        ).append(
            {
                "role": role,
                "content": content,
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
            }
        )

    async def get_response_messages(
        self,
        thread_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        active_thread_id = thread_id or self.thread_id

        if not active_thread_id:
            return []

        return [
            {
                "id": f"msg_{active_thread_id}_{index}",
                "object": "thread.message",
                "role": message["role"],
                "content": [
                    {
                        "type": "text",
                        "text": {
                            "value": message["content"],
                            "annotations": [],
                        },
                    }
                ],
            }
            for index, message in enumerate(
                self.history.get(active_thread_id, [])
            )
        ]

    def get_latest_message_content(
        self,
        messages: list[dict[str, Any]],
    ) -> Optional[tuple[str, list[Any]]]:
        if not messages:
            return None

        text = (
            messages[-1]
            .get("content", [{}])[0]
            .get("text", {})
        )

        return (
            text.get("value", ""),
            text.get("annotations", []),
        )

    async def update_assistant_prompt(
        self,
        assistant_id: str,
        prompt: str,
    ) -> dict[str, Any]:
        self.system_instruction = prompt

        return {
            "id": self.local_assistant_id,
            "instructions": prompt,
            "model": self.current_model_name,
            "object": "codex-cli_assistant_config",
        }

    async def upload_file_to_assistant(
        self,
        path_to_file: str,
    ) -> dict[str, Any]:
        raise NotImplementedError(
            "Codex file upload is not implemented."
        )

    async def update_assistant_files(
        self,
        assistant_id: str,
        file_ids: list[str],
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        raise NotImplementedError(
            "Codex file attachments are not implemented."
        )

    async def delete_assistant(self) -> bool:
        self.system_instruction = None
        self.history.clear()
        self.thread_id = None
        self.last_run = None
        return True

    async def close(self) -> None:
        return None

    def save_conversation_to_file(
        self,
        thread_id: Optional[str] = None,
        output_dir: Optional[str] = None,
    ) -> None:
        active_thread_id = thread_id or self.thread_id

        if not active_thread_id:
            return

        messages = self.history.get(active_thread_id)

        if not messages:
            return

        output_dir = output_dir or os.path.join(
            os.path.dirname(__file__),
            "conversations",
            "assistant_codex",
        )

        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%SZ")

        filename = (
            f"conversation_codex_"
            f"{active_thread_id}_"
            f"{timestamp}.json"
        )

        with open(
            os.path.join(output_dir, filename),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                messages,
                handle,
                ensure_ascii=False,
                indent=2,
            )