from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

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
        self.history: dict[str, list[dict[str, Any]]] = {}

    # ------------------------------------------------------------------
    # Assistant lifecycle ----------------------------------------------
    # ------------------------------------------------------------------
    async def initialize(self) -> None:
        if self.assistant_id:
            try:
                self.assistant = await self.client.beta.assistants.retrieve(self.assistant_id)
                logger.info(f"Retrieved OpenAI assistant {self.assistant_id}")
            except Exception as e:
                logger.error(f"Failed to retrieve OpenAI assistant {self.assistant_id}: {e}")
                self.assistant = None


    async def create_assistant(self, name: str, instructions: str, model: str) -> tuple[Assistant, Thread]:
        """Create a new assistant and an initial thread."""
        self.assistant = await self.client.beta.assistants.create(
            name=name, instructions=instructions, model=model
        )
        self.assistant_id = self.assistant.id
        logger.info(f"Created OpenAI assistant {self.assistant_id} with model {model}")        
        thread = await self.create_thread()
        return self.assistant, thread

    async def delete_assistant(self) -> bool:
        """Delete the assistant on the server and clear local state."""
        if not self.assistant_id:
            logger.warning("No OpenAI assistant_id set to delete.")
            return False
        try:
            await self.client.beta.assistants.delete(assistant_id=self.assistant_id)
            logger.info(f"Deleted OpenAI assistant {self.assistant_id}")
            self.assistant_id = None
            self.assistant = None
            return True
        except Exception as e:
            logger.error(f"Failed to delete OpenAI assistant {self.assistant_id}: {e}")
            return False

    # ------------------------------------------------------------------
    # Threads -----------------------------------------------------------
    # ------------------------------------------------------------------
    async def create_thread(self) -> Thread:
        thread = await self.client.beta.threads.create()
        logger.debug(f"Created OpenAI thread {thread.id}")
        self.history[thread.id] = [] # Initialize history for the new thread
        return thread
    
    async def delete_thread(self, thread_id: str) -> bool:
        """Deletes a thread from the server."""
        if not thread_id:
            logger.warning("No OpenAI thread_id provided to delete.")
            return False
        try:
            await self.client.beta.threads.delete(thread_id=thread_id)
            logger.info(f"Deleted OpenAI thread {thread_id}")
            if thread_id in self.history:
                del self.history[thread_id]
            return True
        except Exception as e:
            logger.error(f"Failed to delete OpenAI thread {thread_id}: {e}")
            return False

    # ------------------------------------------------------------------
    # Runs & messaging --------------------------------------------------
    # ------------------------------------------------------------------
    def _ensure_thread_and_assistant(self, thread_id_override: Optional[str] = None) -> str:
        active_thread_id = thread_id_override or self.thread_id
        if not active_thread_id:
            raise ValueError("No active or specified OpenAI thread.")
        if not self.assistant_id:
            raise ValueError("No OpenAI assistant configured or created for this operation.")
        return active_thread_id

    @backoff.on_exception(backoff.expo, RateLimitError, max_tries=5)
    async def submit_message_to_assistant(self, text: str, thread_id: Optional[str] = None) -> Run:
        active_thread_id = self._ensure_thread_and_assistant(thread_id)
        
        await self.client.beta.threads.messages.create(
            thread_id=active_thread_id, role="user", content=text
        )
        self.history.setdefault(active_thread_id, []).append(
            {"role": "user", "content": text, "ts": datetime.now(timezone.utc).isoformat()}
        )
        logger.debug(f"Submitted message to OpenAI thread {active_thread_id}")
        self.run = await self.client.beta.threads.runs.create(
            thread_id=active_thread_id, assistant_id=self.assistant_id
        )
        return self.run

    @backoff.on_exception(backoff.expo, RateLimitError)
    async def _create_run(self, model_override: Optional[str] = None) -> Run:
        params = {"thread_id": self.thread_id, "assistant_id": self.assistant_id}
        if model_override:
            params["model"] = model_override
        self.run = await self.client.beta.threads.runs.create(**params)  # type: ignore[arg-type]
        return self.run

    async def wait_on_run(self, run_obj: Optional[Run] = None, thread_id_obj: Optional[str] = None) -> Run:
        current_run = run_obj or self.run
        active_thread_id = thread_id_obj or self.thread_id

        if not active_thread_id or not current_run:
            raise ValueError("OpenAI run or thread_id not specified or available in implementation.")
        
        logger.debug(f"Waiting on OpenAI run {current_run.id} in thread {active_thread_id}")
        while current_run.status in {"queued", "in_progress"}:
            await asyncio.sleep(0.5)
            current_run = await self.client.beta.threads.runs.retrieve(
                thread_id=active_thread_id, run_id=current_run.id
            )
        self.run = current_run
        logger.debug(f"OpenAI run {current_run.id} finished with status: {current_run.status}")
        return current_run

    # ------------------------------------------------------------------
    # Retrieval ---------------------------------------------------------
    # ------------------------------------------------------------------
    @backoff.on_exception(backoff.expo, RateLimitError, max_tries=3)
    async def get_response_messages(self, thread_id: Optional[str] = None) -> list[Message]:
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id:
            raise ValueError("No OpenAI thread_id specified for retrieving messages.")
        
        messages_page = await self.client.beta.threads.messages.list(
            thread_id=active_thread_id, order="asc" # Get messages in chronological order
        )
        return messages_page.data

    # ------------------------------------------------------------------
    # Files -------------------------------------------------------------
    # ------------------------------------------------------------------
    async def upload_file_to_assistant(self, path: str) -> FileObject:
        if not self.assistant_id:
            raise ValueError("No OpenAI assistant to upload file to.")
        with open(path, "rb") as fh:
            file_obj = await self.client.files.create(file=fh, purpose="assistants")
        logger.info(f"Uploaded file {path} to OpenAI, File ID: {file_obj.id}")
        return file_obj

    async def update_assistant_files(self, file_ids: list[str], tools: list[dict[str, Any]] | None = None) -> Assistant:
        if not self.assistant_id:
            raise ValueError("No OpenAI assistant_id to update files for.")
        params: dict[str, Any] = {"file_ids": file_ids}
        if tools is not None: # Only include tools if provided, to not overwrite existing ones with None
            params["tools"] = tools
        
        self.assistant = await self.client.beta.assistants.update(self.assistant_id, **params) # type: ignore[arg-type]
        logger.info(f"Updated files for OpenAI assistant {self.assistant_id}. File IDs: {file_ids}")
        return self.assistant

    async def update_assistant_prompt(self, instructions: str) -> Assistant:
        if not self.assistant_id:
            raise ValueError("No OpenAI assistant_id to update.")
        self.assistant = await self.client.beta.assistants.update(
            self.assistant_id, instructions=instructions # type: ignore[arg-type]
        )
        logger.info(f"Updated instructions for OpenAI assistant {self.assistant_id}")
        return self.assistant

    # ------------------------------------------------------------------
    # Content helpers ---------------------------------------------------
    # ------------------------------------------------------------------
    @staticmethod
    def extract_message_content(messages: list[Message]):
        results: list[tuple[str, list[Any]]] = []
        for msg in messages:
            for block in msg.content:
                if block.type == "text":
                    results.append((block.text.value, block.text.annotations))
        return results

    @staticmethod
    def get_latest_message_content(messages: list[Message]):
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
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        with open(os.path.join(out_dir, f"conversation_openai_{thread_id}_{ts}.json"), "w", encoding="utf-8") as fh:
            json.dump(self.history[thread_id], fh, ensure_ascii=False, indent=2)
