from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import backoff
import dotenv
from openai import AsyncOpenAI, RateLimitError
from openai.types.beta.assistant import Assistant
from openai.types.beta.thread import Thread
from openai.types.beta.threads.message import Message
from openai.types.beta.threads.run import Run
from openai.types.file_object import FileObject

logger = logging.getLogger(__name__)


class OpenAIAssistantImplementation:
    """Thin wrapper exposing OpenAI Assistants through a small, predictable API."""

    # ------------------------------------------------------------------
    # Construction ------------------------------------------------------
    # ------------------------------------------------------------------
    def __init__(self, api_key: str, assistant_id: Optional[str] = None):
        self.client = AsyncOpenAI(api_key=api_key)
        self.assistant_id = assistant_id
        self.assistant: Optional[Assistant] = None
        self.thread_id: Optional[str] = None
        self.run: Optional[Run] = None
        self.history: Dict[str, List[Dict[str, Any]]] = {}

    # ------------------------------------------------------------------
    # Helpers -----------------------------------------------------------
    # ------------------------------------------------------------------
    @staticmethod
    def _env_path() -> str:
        return os.path.join(os.path.dirname(__file__), ".env")

    def _save_assistant_id(self) -> None:
        """Persist *assistant_id* to .env (key: ASSISTANT_ID)."""
        if not self.assistant_id:
            return
        dotenv.set_key(self._env_path(), "ASSISTANT_ID", self.assistant_id)

    # ------------------------------------------------------------------
    # Assistant lifecycle ----------------------------------------------
    # ------------------------------------------------------------------
    async def initialize(self) -> None:
        """Retrieve existing assistant if *assistant_id* is present."""
        if self.assistant_id:
            self.assistant = await self.client.beta.assistants.retrieve(self.assistant_id)

    async def create_assistant(self, name: str, instructions: str, model: str) -> Tuple[Assistant, Thread]:
        """Create a new assistant and an initial thread."""
        self.assistant = await self.client.beta.assistants.create(
            name=name, instructions=instructions, model=model
        )
        self.assistant_id = self.assistant.id
        self._save_assistant_id()
        thread = await self.create_thread()
        return self.assistant, thread

    async def delete_assistant(self) -> bool:
        """Delete the assistant on the server and clear local state."""
        if not self.assistant_id:
            return False
        await self.client.beta.assistants.delete(assistant_id=self.assistant_id)
        self.assistant_id = None
        self.assistant = None
        return True

    # ------------------------------------------------------------------
    # Threads -----------------------------------------------------------
    # ------------------------------------------------------------------
    async def create_thread(self) -> Thread:
        thread = await self.client.beta.threads.create()
        self.thread_id = thread.id
        self.history[self.thread_id] = []
        return thread

    # ------------------------------------------------------------------
    # Runs & messaging --------------------------------------------------
    # ------------------------------------------------------------------
    def _ensure_thread(self):
        if not self.thread_id:
            raise ValueError("No active thread – create one first")

    @backoff.on_exception(backoff.expo, RateLimitError)
    async def submit_message_to_assistant(self, text: str, thread_id: Optional[str] = None) -> Run:
        """Send *text* and start a new run."""
        self.thread_id = thread_id or self.thread_id
        self._ensure_thread()

        await self.client.beta.threads.messages.create(
            thread_id=self.thread_id, role="user", content=text
        )
        self.history[self.thread_id].append(
            {"role": "user", "content": text, "ts": datetime.now(timezone.utc).isoformat()}
        )
        return await self._create_run()

    @backoff.on_exception(backoff.expo, RateLimitError)
    async def _create_run(self, model_override: Optional[str] = None) -> Run:
        params = {"thread_id": self.thread_id, "assistant_id": self.assistant_id}
        if model_override:
            params["model"] = model_override
        self.run = await self.client.beta.threads.runs.create(**params)  # type: ignore[arg-type]
        return self.run

    async def wait_on_run(self) -> Run:
        """Poll until the current run is finished."""
        if not (self.thread_id and self.run):
            raise ValueError("Run not started")
        while self.run.status in {"queued", "in_progress"}:
            await asyncio.sleep(0.5)
            self.run = await self.client.beta.threads.runs.retrieve(
                thread_id=self.thread_id, run_id=self.run.id
            )
        return self.run

    # ------------------------------------------------------------------
    # Retrieval ---------------------------------------------------------
    # ------------------------------------------------------------------
    @backoff.on_exception(backoff.expo, RateLimitError)
    async def get_response_messages(self, thread_id: Optional[str] = None) -> List[Message]:
        thread_id = thread_id or self.thread_id
        if not thread_id:
            raise ValueError("No thread_id specified")
        page = await self.client.beta.threads.messages.list(thread_id=thread_id, order="asc")
        return page.data

    # ------------------------------------------------------------------
    # Files -------------------------------------------------------------
    # ------------------------------------------------------------------
    async def upload_file_to_assistant(self, path: str) -> FileObject:
        """Upload a local file for assistant use."""
        with open(path, "rb") as fh:
            return await self.client.files.create(file=fh, purpose="assistants")

    async def update_assistant_files(self, file_ids: List[str], tools: List[Dict[str, Any]] | None = None) -> Assistant:
        params: Dict[str, Any] = {"file_ids": file_ids}
        if tools is not None:
            params["tools"] = tools
        self.assistant = await self.client.beta.assistants.update(self.assistant_id, **params)  # type: ignore[arg-type]
        return self.assistant

    async def update_assistant_prompt(self, prompt: str) -> Assistant:
        self.assistant = await self.client.beta.assistants.update(
            self.assistant_id, instructions=prompt  # type: ignore[arg-type]
        )
        return self.assistant

    # ------------------------------------------------------------------
    # Content helpers ---------------------------------------------------
    # ------------------------------------------------------------------
    @staticmethod
    def extract_message_content(messages: List[Message]):
        results: List[Tuple[str, List[Any]]] = []
        for msg in messages:
            for block in msg.content:
                if block.type == "text":
                    results.append((block.text.value, block.text.annotations))
        return results

    @staticmethod
    def get_latest_message_content(messages: List[Message]):
        return OpenAIAssistantImplementation.extract_message_content(messages[-1:])[0] if messages else None

    # ------------------------------------------------------------------
    # Persistence -------------------------------------------------------
    # ------------------------------------------------------------------
    def save_conversation_to_file(self, thread_id: Optional[str] = None, out_dir: Optional[str] = None) -> None:
        thread_id = thread_id or self.thread_id
        if not thread_id or thread_id not in self.history:
            return
        out_dir = out_dir or os.path.join(os.path.dirname(__file__), "conversations", "assistant")
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        with open(os.path.join(out_dir, f"conversation_openai_{thread_id}_{ts}.json"), "w", encoding="utf-8") as fh:
            json.dump(self.history[thread_id], fh, ensure_ascii=False, indent=2)
