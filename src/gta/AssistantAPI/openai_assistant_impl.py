# src/gta/AssistantAPI/openai_assistant_impl.py
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import backoff
from openai import APIConnectionError, AsyncOpenAI, BadRequestError, InternalServerError, RateLimitError
from openai.types.file_object import FileObject

from gta.AssistantAPI.run_result import RunResult

logger = logging.getLogger(__name__)

_OPENAI_RETRYABLE = (RateLimitError, InternalServerError, APIConnectionError)


def _log_openai_backoff(details: dict) -> None:
    logger.warning(
        "OpenAI transient error (attempt %d, %.1fs elapsed): %s - retrying in %.1fs",
        details["tries"],
        details["elapsed"],
        details.get("exception"),
        details["wait"],
    )


class OpenAIAssistantImplementation:
    """
    Modern implementation using the OpenAI Responses API (2026).

    Architecture:
    - Manages 'Assistant' configuration (instructions, tools, files) locally.
    - Uses 'Conversations' for thread state.
    - Uses 'Responses' for generation.
    - Implements Prompt Caching for cost efficiency.
    """

    def __init__(
        self,
        api_key: str,
        assistant_id: Optional[str] = None,
        *,
        fallback_model: Optional[str] = None,
        max_retries: int = 3,
        retry_max_wait: float = 60.0,
    ) -> None:
        self.client = AsyncOpenAI(api_key=api_key)
        self.assistant_id = assistant_id or f"local_asst_{os.urandom(4).hex()}"

        self.current_model: str = "gpt-4o"
        self.fallback_model = fallback_model
        self.is_on_fallback_model = False
        self.system_instructions: Optional[str] = None
        self.tools_config: List[Dict[str, Any]] = []
        self.attached_file_ids: List[str] = []

        self.thread_id: Optional[str] = None
        self.last_run_result: Optional[RunResult] = None
        self.history: Dict[str, List[Dict[str, Any]]] = {}

        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait

    @property
    def assistant(self) -> Any:
        return type(
            "AssistantMock",
            (),
            {
                "id": self.assistant_id,
                "model": self.current_model,
                "instructions": self.system_instructions,
                "name": "Virtual Assistant",
                "tools": self.tools_config,
                "file_ids": self.attached_file_ids,
            },
        )()

    async def initialize(self) -> None:
        if self.assistant_id:
            logger.info("Initialized OpenAI impl with virtual assistant ID %s", self.assistant_id)

    async def create_assistant(self, name: str, instructions: str, model: str) -> tuple[Any, Any]:
        self.system_instructions = instructions
        self.current_model = model
        logger.info("Configured virtual OpenAI assistant %s (%s)", self.assistant_id, model)
        thread_mock = await self.create_thread()
        return self.assistant, thread_mock

    async def delete_assistant(self) -> bool:
        self.system_instructions = None
        self.attached_file_ids = []
        self.tools_config = []
        logger.info("Reset virtual OpenAI assistant %s", self.assistant_id)
        return True

    async def update_assistant_prompt(self, instructions: str) -> Any:
        self.system_instructions = instructions
        logger.info("Updated instructions for virtual assistant %s", self.assistant_id)
        return self.assistant

    async def create_thread(self) -> Any:
        conversation = await self.client.conversations.create()
        self.thread_id = conversation.id
        self.history[self.thread_id] = []
        logger.debug("Created OpenAI conversation %s", self.thread_id)
        return conversation

    async def delete_thread(self, thread_id: str) -> bool:
        if thread_id in self.history:
            del self.history[thread_id]
        if self.thread_id == thread_id:
            self.thread_id = None
        return True

    def _generate_cache_key(self) -> str:
        content = f"{self.system_instructions or ''}-{json.dumps(self.tools_config, sort_keys=True)}"
        return hashlib.md5(content.encode()).hexdigest()

    def _log_message(self, thread_id: str, role: str, content: str, annotations: list | None = None) -> None:
        self.history.setdefault(thread_id, []).append(
            {
                "role": role,
                "content": content,
                "annotations": annotations or [],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    @staticmethod
    def _response_to_run_result(response_obj: Any) -> RunResult:
        return RunResult(
            id=response_obj.id,
            status=getattr(response_obj, "status", "unknown"),
            model=getattr(response_obj, "model", None),
            usage=getattr(response_obj, "usage", None),
            output=getattr(response_obj, "output", None),
        )

    async def submit_message_to_assistant(self, text: str, thread_id: Optional[str] = None) -> RunResult:
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id:
            raise ValueError("No active conversation (thread) ID.")

        input_items: List[Dict[str, Any]] = [{"role": "user", "content": text}]
        if self.attached_file_ids:
            for fid in self.attached_file_ids:
                input_items.append({"type": "file_search_file" if "pdf" in fid else "image_file", "file_id": fid})

        cache_key = self._generate_cache_key()
        create_kwargs: Dict[str, Any] = {
            "model": self.current_model,
            "conversation": active_thread_id,
            "input": input_items,
            "store": True,
            "prompt_cache_key": cache_key,
            "prompt_cache_retention": "24h",
        }
        if self.system_instructions is not None:
            create_kwargs["instructions"] = self.system_instructions
        if self.tools_config:
            create_kwargs["tools"] = self.tools_config

        @backoff.on_exception(
            backoff.expo,
            _OPENAI_RETRYABLE,
            max_tries=self.max_retries,
            max_value=self.retry_max_wait,
            on_backoff=_log_openai_backoff,
        )
        async def _call() -> Any:
            try:
                return await self.client.responses.create(**create_kwargs)
            except BadRequestError as e:
                error_msg = str(e).lower()
                if "parameter" in error_msg or "invalid_request_error" in error_msg or "prompt_cache" in error_msg:
                    logger.warning("Model %s rejected cache params (%s). Retrying without caching.", self.current_model, e)
                    create_kwargs.pop("prompt_cache_key", None)
                    create_kwargs.pop("prompt_cache_retention", None)
                    return await self.client.responses.create(**create_kwargs)
                raise

        try:
            response = await _call()
        except RateLimitError:
            if self.fallback_model and not self.is_on_fallback_model:
                logger.info("OpenAI rate limit for %s; switching to fallback model %s", self.current_model, self.fallback_model)
                self.current_model = self.fallback_model
                self.is_on_fallback_model = True
                return await self.submit_message_to_assistant(text, active_thread_id)
            raise

        # Log only after success to avoid duplicate history entries on retry.
        self._log_message(active_thread_id, "user", text)
        self.last_run_result = self._response_to_run_result(response)

        if hasattr(response, "output"):
            for item in response.output:
                if item.type == "message" and item.role == "assistant":
                    for content_part in item.content:
                        if content_part.type == "output_text":
                            text_val = content_part.text
                            if not isinstance(text_val, str):
                                text_val = json.dumps(text_val)
                            self._log_message(
                                active_thread_id,
                                "assistant",
                                text_val,
                                getattr(content_part, "annotations", []),
                            )

        return self.last_run_result

    async def wait_on_run(self, run_obj: Optional[RunResult] = None, thread_id_obj: Optional[str] = None) -> RunResult:
        run_result = run_obj or self.last_run_result
        if not run_result:
            raise ValueError("No response object to wait on.")
        if run_result.status in ["completed", "failed", "cancelled"]:
            return run_result
        while run_result.status in ["queued", "in_progress"]:
            await asyncio.sleep(0.5)
            updated_resp = await self.client.responses.retrieve(run_result.id)
            run_result = self._response_to_run_result(updated_resp)
        self.last_run_result = run_result
        return run_result

    @backoff.on_exception(backoff.expo, _OPENAI_RETRYABLE, max_tries=3)
    async def get_response_messages(self, thread_id: Optional[str] = None) -> list[Any]:
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id:
            raise ValueError("No thread_id specified.")
        local_msgs = self.history.get(active_thread_id, [])
        mock_messages = []
        for msg in local_msgs:
            content_obj = type(
                "Content",
                (),
                {
                    "type": "text",
                    "text": type(
                        "Text",
                        (),
                        {"value": msg["content"], "annotations": msg["annotations"]},
                    )(),
                },
            )()
            msg_obj = type("Message", (), {"role": msg["role"], "content": [content_obj]})()
            mock_messages.append(msg_obj)
        return mock_messages

    @staticmethod
    def extract_message_content(messages: list[Any]) -> list[tuple[str, list[Any]]]:
        results: list[tuple[str, list[Any]]] = []
        for msg in messages:
            for block in msg.content:
                if block.type == "text":
                    results.append((block.text.value, block.text.annotations))
        return results

    @staticmethod
    def get_latest_message_content(messages: list[Any]) -> Optional[tuple[str, list[Any]]]:
        return OpenAIAssistantImplementation.extract_message_content(messages[-1:])[0] if messages else None

    async def upload_file_to_assistant(self, path: str) -> FileObject:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        with open(path, "rb") as fh:
            file_obj = await self.client.files.create(file=fh, purpose="assistants")
        logger.info("Uploaded file %s, ID: %s", path, file_obj.id)
        return file_obj

    async def update_assistant_files(self, file_ids: list[str], tools: list[dict[str, Any]] | None = None) -> Any:
        self.attached_file_ids = file_ids
        if tools is not None:
            self.tools_config = tools
        logger.info("Updated config: %d files, %d tools.", len(file_ids), len(self.tools_config))
        return self.assistant

    def save_conversation_to_file(self, thread_id: Optional[str] = None, out_dir: Optional[str] = None) -> None:
        thread_id = thread_id or self.thread_id
        if not thread_id or thread_id not in self.history:
            return
        out_dir = out_dir or os.path.join(os.path.dirname(__file__), "conversations", "assistant")
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fname = f"conversation_openai_{thread_id}_{ts}.json"
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as fh:
            json.dump(self.history[thread_id], fh, ensure_ascii=False, indent=2)

    async def close(self) -> None:
        if self.client:
            await self.client.close()
            logger.debug("OpenAI HTTP client closed.")
