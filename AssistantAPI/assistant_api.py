import asyncio
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import dotenv

from model_definitions import (
    resolve_model_api,
    OPENAI_API_KEY_ENV,
    GOOGLE_API_KEY_ENV,
)
from AssistantAPI.openai_assistant_impl import OpenAIAssistantImplementation
from AssistantAPI.gemini_assistant_impl import GeminiAssistantImplementation

# ---------------------------------------------------------------------------
# Logging -------------------------------------------------------------------
# ---------------------------------------------------------------------------
LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(
        LOG_DIR, datetime.now().strftime("assistant_api_%Y%m%dT%H%M%S.log")
    ),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public facade --------------------------------------------------------------
# ---------------------------------------------------------------------------
GeminiMsg = Dict[str, Any]
GeminiRun = Dict[str, Any]
GeminiAssistant = Dict[str, Any]
GeminiThreadId = str


class AssistantAPIClient:
    """Unified wrapper around OpenAI Assistants and Google Gemini."""

    # ---------------------------------------------------------------------
    # Construction ---------------------------------------------------------
    # ---------------------------------------------------------------------
    def __init__(self, model_name_for_creation: str, assistant_id: Optional[str] = None):
        """Create a client. If *assistant_id* is given, reuse it; otherwise, a new
        assistant will be created using *model_name_for_creation* to decide the
        provider (OpenAI vs Gemini).
        """
        self._env_path = os.path.join(os.path.dirname(__file__), ".env")
        dotenv.load_dotenv(self._env_path)

        self.model_name, self.api_type = resolve_model_api(model_name_for_creation)
        logger.info("Client initialised for %s (model %s)", self.api_type, self.model_name)

        self.assistant_id: Optional[str] = assistant_id
        self.thread_id: Optional[str] = None
        self.run: Optional[Union[Any, GeminiRun]] = None
        self.assistant_obj: Optional[Union[Any, GeminiAssistant]] = None

        if self.api_type == "openai":
            key = os.getenv(OPENAI_API_KEY_ENV)
            if not key:
                raise EnvironmentError(f"{OPENAI_API_KEY_ENV} not set")
            self.impl: Union[OpenAIAssistantImplementation, GeminiAssistantImplementation] = (
                OpenAIAssistantImplementation(api_key=key, assistant_id=assistant_id)
            )
        else:
            key = os.getenv(GOOGLE_API_KEY_ENV)
            if not key:
                raise EnvironmentError(f"{GOOGLE_API_KEY_ENV} not set")
            self.impl = GeminiAssistantImplementation(
                api_key=key, model_name=self.model_name, assistant_id=assistant_id
            )

    # ------------------------------------------------------------------
    # Convenience -------------------------------------------------------
    # ------------------------------------------------------------------
    def _save_to_env(self, key: str, value: str) -> None:
        """Persist *value* under *key* in `.env`."""
        dotenv.set_key(self._env_path, key, value)

    # ------------------------------------------------------------------
    # High-level operations --------------------------------------------
    # ------------------------------------------------------------------
    async def initialize(self) -> None:
        """Load an existing assistant if *assistant_id* was provided."""
        await self.impl.initialize()
        if self.api_type == "openai":
            self.assistant_obj = self.impl.assistant
            if self.impl.assistant_id and not self.assistant_id:
                self.assistant_id = self.impl.assistant_id

    async def create_assistant(
        self, name: str, instructions: str, model: str
    ) -> Tuple[Union[Any, GeminiAssistant], Union[Any, GeminiThreadId]]:
        """Create a brand-new assistant and its first thread."""
        resolved_model, api_type = resolve_model_api(model)
        if api_type != self.api_type:
            raise ValueError("Model and client provider mismatch")

        # Update Gemini impl model name if user overrides it here.
        if self.api_type == "google":
            self.impl.model_name = resolved_model

        assistant, thread = await self.impl.create_assistant(
            name, instructions, resolved_model
        )
        self.assistant_obj = assistant
        self.thread_id = thread.id if self.api_type == "openai" else thread
        self.assistant_id = assistant.id if hasattr(assistant, "id") else assistant.get("id")

        if self.api_type == "openai":
            self._save_to_env("ASSISTANT_ID", self.assistant_id)

        return assistant, thread

    # Threads -----------------------------------------------------------
    async def create_thread(self) -> Union[Any, GeminiThreadId]:
        """Start a new conversation thread."""
        thread = await self.impl.create_thread()
        self.thread_id = thread.id if self.api_type == "openai" else thread
        return thread

    # Runs & messages ---------------------------------------------------
    async def submit_message_to_assistant(
        self, message: str, thread_id: Optional[str] = None
    ) -> Union[Any, GeminiRun]:
        """Send *message* and return the resulting run information."""
        self.thread_id = thread_id or self.thread_id
        if not self.thread_id:
            raise ValueError("No thread_id available – create a thread first")
        self.run = await self.impl.submit_message_to_assistant(message, self.thread_id)
        return self.run

    async def wait_on_run(self) -> Union[Any, GeminiRun]:
        """Block until the current run finishes (no-op for Gemini)."""
        if not self.run:
            raise ValueError("No run in progress")
        self.run = await self.impl.wait_on_run(self.run, self.thread_id)
        return self.run

    async def get_response_messages(self) -> List[Union[Any, GeminiMsg]]:
        """Return all messages in the current thread."""
        if not self.thread_id:
            raise ValueError("No active thread")
        return await self.impl.get_response_messages(self.thread_id)

    # Content helpers ---------------------------------------------------
    def get_message_contents(self, messages: List[Any]):
        return self.impl.extract_message_content(messages)

    def get_latest_message_content(self, messages: List[Any]):
        return self.impl.get_latest_message_content(messages)

    # File management ---------------------------------------------------
    async def upload_file_to_assistant(self, path: str):
        return await self.impl.upload_file_to_assistant(path)

    async def update_assistant_files(self, file_ids: List[str], tools: List[Dict[str, Any]] | None = None):
        if not self.assistant_id:
            raise ValueError("Assistant not created")
        self.assistant_obj = await self.impl.update_assistant_files(
            self.assistant_id, file_ids, tools
        )
        return self.assistant_obj

    async def update_assistant_prompt(self, prompt: str):
        if not self.assistant_id:
            raise ValueError("Assistant not created")
        self.assistant_obj = await self.impl.update_assistant_prompt(
            self.assistant_id, prompt
        )
        return self.assistant_obj

    # Persistence -------------------------------------------------------
    def save_conversation_to_file(self):
        if not self.thread_id:
            logger.warning("No thread to save")
            return
        out_dir = os.path.join(os.path.dirname(__file__), "conversations", "assistant")
        self.impl.save_conversation_to_file(self.thread_id, output_dir=out_dir)

    # Deletion ----------------------------------------------------------
    async def delete_assistant(self) -> bool:
        ok = await self.impl.delete_assistant()
        if ok:
            self.assistant_id = None
            self.assistant_obj = None
        return ok


# ---------------------------------------------------------------------------
# Minimal CLI test -----------------------------------------------------------
# ---------------------------------------------------------------------------
async def _demo():
    """Small demonstration when run directly."""
    client = AssistantAPIClient("gpt-4o")
    await client.initialize()

    if not client.assistant_id:
        await client.create_assistant("Demo", "You are concise.", "gpt-4o")
    await client.create_thread()
    await client.submit_message_to_assistant("Hello! How are you?")
    await client.wait_on_run()
    msgs = await client.get_response_messages()
    print(client.get_latest_message_content(msgs)[0])


if __name__ == "__main__":
    asyncio.run(_demo())
