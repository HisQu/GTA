from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import backoff
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

from gta.AssistantAPI.run_result import RunResult
from gta.model_definitions import (
    get_kisski_chat_completion_params,
    get_kisski_timeout_seconds,
)
from gta.provider_errors import ProviderRequestTimeoutError

logger = logging.getLogger(__name__)

_KISSKI_RETRYABLE = (
    RateLimitError,
    InternalServerError,
    APIConnectionError,
)


def _log_kisski_backoff(details: dict) -> None:
    logger.warning(
        "KISSKI transient error (attempt %d, %.1fs elapsed): %s - retrying in %.1fs",
        details["tries"],
        details["elapsed"],
        details.get("exception"),
        details["wait"],
    )


class KisskiAssistantImplementation:
    """
    Local assistant facade backed by KISSKI's OpenAI-compatible chat API.

    KISSKI exposes chat completions rather than OpenAI Assistants/Responses, so
    this class keeps assistant and thread state locally like the Gemini adapter.
    """

    def __init__(
        self,
        api_key: str,
        model_name: str,
        assistant_id: Optional[str] = None,
        *,
        base_url: str,
        fallback_model: Optional[str] = None,
        max_retries: int = 3,
        retry_max_wait: float = 60.0,
    ) -> None:
        self.timeout_seconds = get_kisski_timeout_seconds()
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,
            timeout=self.timeout_seconds,
        )
        self.initial_model_name = model_name
        self.current_model_name = model_name
        self.fallback_model = fallback_model
        self.is_on_fallback_model = False
        self.local_assistant_id = assistant_id or f"local_kisski_asst_{uuid.uuid4().hex}"
        self.system_instruction: Optional[str] = None
        self.thread_id: Optional[str] = None
        self.history: dict[str, list[dict[str, Any]]] = {}
        self.last_run: Optional[RunResult] = None
        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait

    async def initialize(self) -> None:
        logger.info("Initialized KISSKI impl with local assistant ID %s", self.local_assistant_id)

    async def create_assistant(self, name: str, instructions: str, model: str) -> tuple[dict[str, Any], str]:
        self.system_instruction = instructions
        self.current_model_name = model
        assistant_config = {
            "id": self.local_assistant_id,
            "name": name,
            "instructions": instructions,
            "model": self.current_model_name,
            "object": "kisski_assistant_config",
        }
        thread_id = await self.create_thread()
        return assistant_config, thread_id

    async def create_thread(self) -> str:
        thread_id = str(uuid.uuid4())
        self.history[thread_id] = []
        self.thread_id = thread_id
        return thread_id

    async def delete_thread(self, thread_id: str) -> bool:
        self.history.pop(thread_id, None)
        if self.thread_id == thread_id:
            self.thread_id = None
        return True

    def _log_message(self, thread_id: str, role: str, content: str, annotations: list | None = None) -> None:
        self.history.setdefault(thread_id, []).append(
            {
                "role": role,
                "content": content,
                "annotations": annotations or [],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    def _make_messages(self, thread_id: str, message_content: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if self.system_instruction:
            messages.append({"role": "system", "content": self.system_instruction})
        for msg in self.history.get(thread_id, []):
            if msg["role"] in {"user", "assistant"}:
                messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": message_content})
        return messages

    async def submit_message_to_assistant(self, message_content: str, thread_id: Optional[str] = None) -> RunResult:
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id:
            raise ValueError("No active thread")

        messages = self._make_messages(active_thread_id, message_content)

        @backoff.on_exception(
            backoff.expo,
            _KISSKI_RETRYABLE,
            max_tries=self.max_retries,
            max_value=self.retry_max_wait,
            on_backoff=_log_kisski_backoff,
        )
        async def _call() -> Any:
            try:
                return await self.client.chat.completions.create(
                    model=self.current_model_name,
                    messages=messages,
                    **get_kisski_chat_completion_params(self.current_model_name),
                )
            except APITimeoutError as exc:
                raise ProviderRequestTimeoutError(
                    provider="KISSKI",
                    model=self.current_model_name,
                    timeout_seconds=self.timeout_seconds,
                ) from exc

        try:
            response = await _call()
        except RateLimitError:
            if self.fallback_model and not self.is_on_fallback_model:
                logger.info("KISSKI rate limit for %s; switching to fallback model %s", self.current_model_name, self.fallback_model)
                self.current_model_name = self.fallback_model
                self.is_on_fallback_model = True
                return await self.submit_message_to_assistant(message_content, active_thread_id)
            raise
        response_text = response.choices[0].message.content or ""

        self._log_message(active_thread_id, "user", message_content)
        self._log_message(active_thread_id, "assistant", response_text)
        self.last_run = RunResult(
            id=getattr(response, "id", str(uuid.uuid4())),
            status="completed",
            model=getattr(response, "model", self.current_model_name),
            usage=getattr(response, "usage", None),
        )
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

    async def wait_on_run(self, run: RunResult, thread_id: Optional[str] = None) -> RunResult:
        return run

    async def upload_file_to_assistant(self, path_to_file: str) -> dict[str, Any]:
        raise NotImplementedError("KISSKI file upload is not implemented by this adapter.")

    async def update_assistant_files(
        self, assistant_id: str, file_ids: list[str], tools: Optional[list[dict[str, Any]]] = None
    ) -> dict[str, Any]:
        return {
            "id": assistant_id,
            "instructions": self.system_instruction,
            "model": self.current_model_name,
            "file_ids_associated": file_ids,
            "tools_configured": tools,
            "object": "kisski_assistant_config",
        }

    async def update_assistant_prompt(self, assistant_id: str, prompt: str) -> dict[str, Any]:
        if self.local_assistant_id != assistant_id:
            logger.warning("ID mismatch in update_prompt: %s != %s", assistant_id, self.local_assistant_id)
        self.system_instruction = prompt
        return {
            "id": self.local_assistant_id,
            "instructions": prompt,
            "model": self.current_model_name,
            "object": "kisski_assistant_config",
        }

    def extract_message_content(self, messages: list[dict[str, Any]]) -> list[tuple[str, list[Any]]]:
        extracted: list[tuple[str, list[Any]]] = []
        for message in messages:
            for block in message.get("content", []):
                if block.get("type") == "text":
                    text = block["text"].get("value", "")
                    annotations = block["text"].get("annotations", [])
                    extracted.append((text, annotations))
        return extracted

    def get_latest_message_content(self, messages: list[dict[str, Any]]) -> Optional[tuple[str, list[Any]]]:
        if not messages:
            return None
        return self.extract_message_content([messages[-1]])[0]

    def save_conversation_to_file(self, thread_id: Optional[str] = None, output_dir: Optional[str] = None) -> None:
        thread_id = thread_id or self.thread_id
        if thread_id not in self.history:
            return
        output_dir = output_dir or os.path.join(os.path.dirname(__file__), "conversations", "assistant")
        os.makedirs(output_dir, exist_ok=True)
        filename = datetime.now(timezone.utc).strftime(f"conversation_kisski_{thread_id}_%Y%m%dT%H%M%SZ.json")
        with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as fh:
            json.dump(self.history[thread_id], fh, ensure_ascii=False, indent=2)

    async def delete_assistant(self) -> bool:
        self.system_instruction = None
        return True

    async def close(self) -> None:
        await self.client.close()
