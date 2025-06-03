# openai_assistant_impl.py

from __future__ import annotations
import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional, List, Tuple

import backoff
from openai import AsyncOpenAI, RateLimitError
from openai.types.beta.assistant import Assistant
from openai.types.beta.thread import Thread
from openai.types.beta.threads.message import Message
from openai.types.beta.threads.run import Run
from openai.types.file_object import FileObject

# Import the ABC
from assistant_abc import AssistantImplementation, AssistantObject, RunObject, ThreadObject, MessageObject

logger = logging.getLogger(__name__)


class OpenAIAssistantImplementation(AssistantImplementation):
    """Thin wrapper exposing OpenAI Assistants through a predictable API, conforming to the AssistantImplementation interface."""

    def __init__(self, api_key: str, assistant_id: Optional[str] = None):
        self.client = AsyncOpenAI(api_key=api_key)
        self.assistant_id = assistant_id
        self.assistant: Optional[Assistant] = None
        self.thread_id: Optional[str] = None
        self.run: Optional[Run] = None
        self.history: dict[str, list[dict[str, Any]]] = {}

    async def initialize(self) -> None:
        if self.assistant_id:
            try:
                self.assistant = await self.client.beta.assistants.retrieve(self.assistant_id)
                logger.info(f"Retrieved OpenAI assistant {self.assistant_id}")
            except Exception as e:
                logger.error(f"Failed to retrieve OpenAI assistant {self.assistant_id}: {e}")
                self.assistant = None

    async def create_assistant(self, name: str, instructions: str, model: str) -> tuple[AssistantObject, ThreadObject]:
        self.assistant = await self.client.beta.assistants.create(
            name=name, instructions=instructions, model=model
        )
        self.assistant_id = self.assistant.id
        logger.info(f"Created OpenAI assistant {self.assistant_id} with model {model}")
        thread = await self.create_thread()
        return self.assistant, thread

    async def delete_assistant(self) -> bool:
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

    async def create_thread(self) -> ThreadObject:
        thread = await self.client.beta.threads.create()
        logger.debug(f"Created OpenAI thread {thread.id}")
        self.history[thread.id] = []
        return thread

    async def delete_thread(self, thread_id: str) -> bool:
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

    @backoff.on_exception(backoff.expo, RateLimitError, max_tries=5)
    async def submit_message_to_assistant(self, message_content: str, thread_id: str) -> RunObject:
        if not self.assistant_id:
            raise ValueError("No OpenAI assistant configured or created for this operation.")
        
        await self.client.beta.threads.messages.create(
            thread_id=thread_id, role="user", content=message_content
        )
        self.history.setdefault(thread_id, []).append(
            {"role": "user", "content": message_content, "ts": datetime.now(timezone.utc).isoformat()}
        )
        logger.debug(f"Submitted message to OpenAI thread {thread_id}")
        self.run = await self.client.beta.threads.runs.create(
            thread_id=thread_id, assistant_id=self.assistant_id
        )
        return self.run

    async def wait_on_run(self, run: RunObject, thread_id: str) -> RunObject:
        if not run or not thread_id:
            raise ValueError("OpenAI run or thread_id not specified or available in implementation.")
        
        current_run: Run = run
        logger.debug(f"Waiting on OpenAI run {current_run.id} in thread {thread_id}")
        while current_run.status in {"queued", "in_progress"}:
            await asyncio.sleep(0.5)
            current_run = await self.client.beta.threads.runs.retrieve(
                thread_id=thread_id, run_id=current_run.id
            )
        self.run = current_run
        logger.debug(f"OpenAI run {current_run.id} finished with status: {current_run.status}")
        return current_run

    @backoff.on_exception(backoff.expo, RateLimitError, max_tries=3)
    async def get_response_messages(self, thread_id: str) -> list[MessageObject]:
        if not thread_id:
            raise ValueError("No OpenAI thread_id specified for retrieving messages.")
        
        messages_page = await self.client.beta.threads.messages.list(
            thread_id=thread_id, order="asc"
        )
        return messages_page.data

    async def update_assistant_prompt(self, new_prompt: str) -> AssistantObject:
        if not self.assistant_id:
            raise ValueError("No OpenAI assistant_id to update.")
        
        self.assistant = await self.client.beta.assistants.update(
            self.assistant_id, instructions=new_prompt
        )
        logger.info(f"Updated instructions for OpenAI assistant {self.assistant_id}")
        return self.assistant

    def get_latest_message_content(self, messages: list[MessageObject]) -> Optional[tuple[str, list[Any]]]:
        if not messages:
            return None
            
        last_message: Message = messages[-1]
        for block in last_message.content:
            if block.type == "text":
                return block.text.value, block.text.annotations
        return None

    def save_conversation_to_file(self, thread_id: str, output_dir: str) -> None:
        if not thread_id or thread_id not in self.history:
            logger.warning(f"No history found for OpenAI thread_id '{thread_id}'. Nothing to save.")
            return

        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        filename = f"conversation_openai_{thread_id}_{ts}.json"
        filepath = os.path.join(output_dir, filename)

        try:
            with open(filepath, "w", encoding="utf-8") as fh:
                json.dump(self.history[thread_id], fh, ensure_ascii=False, indent=2)
            logger.info(f"Successfully saved OpenAI conversation for thread '{thread_id}' to '{filepath}'")
        except Exception as e:
            logger.error(f"Failed to save OpenAI conversation for thread '{thread_id}' to file: {e}")