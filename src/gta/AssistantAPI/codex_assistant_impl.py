from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from gta.AssistantAPI.run_result import RunResult

logger = logging.getLogger(__name__)


class CodexAssistantImplementation:
    """Local assistant facade backed by the Codex-Harness CLI adapter."""

    def __init__(
            self,
            *,
            command: list[str],
            model_name: str,
            assistant_id: Optional[str] = None,
            max_retries: int = 1,
            retry_max_wait: float = 60.0
        )-> None:
        self.command = command
        self.initial_model_name = model_name
        self.current_model_name = model_name
        self.local_assistant_id = assistant_id or f"local_codex_asst_{uuid.uuid4().hex}"
        self.system_instruction: Optional[str] = None
        self.thread_id: Optional[str] = None
        self.history: dict[str, list[dict[str, Any]]] = {}
        self.last_run: Optional[RunResult] = None
        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait

    async def create_assistant(self, name: str, instructions: str, model: str) -> tuple[dict[str, Any], str]:
        self.system_instruction = instructions
        self.current_model_name = model
        assistant_config = {"id": self.local_assistant_id, "name": name, "instructions": instructions,
                            "model": model, "object": "codex_assistant_config"}
        return assistant_config, await self.create_thread()

    async def create_thread(self) -> str:
        thread_id = str(uuid.uuid4())
        self.history[thread_id] = []
        self.thread_id = thread_id
        logger.debug("Created new Codex-cli thread %s", thread_id)
        return thread_id

    async def delete_thread(self, thread_id: str) -> bool:
        if thread_id in self.history:
            del self.history[thread_id]
            return True
        return False

    def _log_message(self, thread_id: str, role: str, content: str, annotations: list | None = None) -> None:
        self.history.setdefault(thread_id, []).append(
            {
                "role": role,
                "content": content,
                "annotations": annotations or [],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    async def _send(self, text: str) -> str:
        if not self.command:
            raise EnvironmentError("GTA_CODEX_COMMAND is empty")
        harness_dir = Path(__file__).resolve().parents[4] / "Codex-Harness"
        request = {"input": text, "config": {"model": "codex", "requestPrompt": self.system_instruction or ""}}
        process = await asyncio.create_subprocess_exec(
            *self.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, cwd=str(harness_dir),
        )
        stdout, stderr = await process.communicate((json.dumps(request) + "\n").encode("utf-8"))
        if process.returncode != 0:
            detail = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Codex process failed with exit code {process.returncode}: {detail}")
        raw = stdout.decode("utf-8", errors="replace").strip()
        if not raw:
            raise RuntimeError("Codex returned empty stdout.")
        try:
            response = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Codex returned invalid JSON.") from exc
        if response.get("status") == "success":
            return str(response.get("output", ""))
        if response.get("status") == "error":
            error = response.get("error") or {}
            raise RuntimeError(f"{error.get('code', 'CODEX_ERROR')}: {error.get('message', 'Unknown error')}")
        raise RuntimeError("Invalid CodexResponse received.")

    async def submit_message_to_assistant(self, message_content: str, thread_id: Optional[str] = None) -> RunResult:
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id:
            raise ValueError("No active thread")
        response_text = await self._send(message_content)
        self._log_message(active_thread_id, "user", message_content)
        self._log_message(active_thread_id, "assistant", response_text)
        self.last_run = RunResult(id=str(uuid.uuid4()), status="completed", model=self.current_model_name)
        return self.last_run

    async def get_response_messages(self, thread_id: Optional[str] = None) -> list[dict[str, Any]]:
        active_thread_id = thread_id or self.thread_id
        messages = []
        for idx, msg_log in enumerate(self.history.get(active_thread_id, [])):
            messages.append(
                {
                    "id": f"msg_{active_thread_id}_{idx}",
                    "object": "thread.message",
                    "role": msg_log["role"],
                    "content": [{"type": "text", "text": {"value": msg_log["content"], "annotations": []}}],
                }
            )
        return messages

    def get_latest_message_content(self, messages: list[dict[str, Any]]) -> Optional[tuple[str, list[Any]]]:
        if not messages:
            return None
        block = messages[-1].get("content", [{}])[0]
        text = block.get("text", {})
        return text.get("value", ""), text.get("annotations", [])

    async def update_assistant_prompt(self, assistant_id: str, prompt: str) -> dict[str, Any]:
        self.system_instruction = prompt
        return {"id": self.local_assistant_id, "instructions": prompt, "model": self.current_model_name,
                "object": "codex_assistant_config"}

    async def upload_file_to_assistant(self, path_to_file: str) -> dict[str, Any]:
        raise NotImplementedError("Codex file upload is not implemented by this adapter.")

    async def update_assistant_files(self, assistant_id: str, file_ids: list[str],
                                     tools: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
        raise NotImplementedError("Codex file attachments are not implemented by this adapter.")

    async def delete_assistant(self) -> bool:
        self.system_instruction = None
        return True

    async def close(self) -> None:
        return None

    def save_conversation_to_file(self, thread_id: Optional[str] = None, output_dir: Optional[str] = None) -> None:
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id or active_thread_id not in self.history:
            return
        output_dir = output_dir or os.path.join(os.path.dirname(__file__), "conversations", "assistant_codex")
        os.makedirs(output_dir, exist_ok=True)
        filename = datetime.now(timezone.utc).strftime(f"conversation_codex_{active_thread_id}_%Y%m%dT%H%M%SZ.json")
        with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as handle:
            json.dump(self.history[active_thread_id], handle, ensure_ascii=False, indent=2)
