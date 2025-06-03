import os
import json
import uuid
import logging
from datetime import datetime, timezone
from typing import Any, Optional

import backoff
import google.generativeai as genai
from google.generativeai.types import GenerateContentResponse
from google.api_core import exceptions as google_exceptions

logger = logging.getLogger(__name__)

# Exceptions that merit a retry via backoff
GEMINI_RETRYABLE_EXCEPTIONS = (
    # google_exceptions.ResourceExhausted,
    google_exceptions.DeadlineExceeded,
    google_exceptions.ServiceUnavailable,
    google_exceptions.InternalServerError,
)


class GeminiAssistantImplementation:
    """Light-weight wrapper mimicking the OpenAI Assistants interface for Google Gemini."""

    def __init__(self, api_key: str, model_name: str, assistant_id: Optional[str] = None,
                 pro_model_name: Optional[str] = None, flash_model_name: Optional[str] = None):
        genai.configure(api_key=api_key)
        self.initial_model_name = model_name # Model specified by user or facade
        self.current_model_name = model_name # Model currently in active use
        self.local_assistant_id = assistant_id or str(uuid.uuid4())

        self.pro_model_name = pro_model_name
        self.flash_model_name = flash_model_name
        self.is_on_fallback_model = (self.current_model_name == self.flash_model_name and self.pro_model_name is not None)
        
        self.system_instruction: Optional[str] = None
        self._last_set_system_instruction: Optional[str] = None
        self.generative_model: Optional[genai.GenerativeModel] = None

        self.threads: dict[str, genai.ChatSession] = {}
        self.history: dict[str, list[dict[str, Any]]] = {}
        self.thread_id: Optional[str] = None
        self.last_run: Optional[dict[str, Any]] = None
        self.files: dict[str, Any] = {} # For file uploads, if used

    # ---------------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------------
    def _get_model(self, force_refresh: bool = False) -> genai.GenerativeModel:
        # Check if the existing model instance is valid based on current settings
        model_needs_refresh = True
        if self.generative_model:
            if self.generative_model.model_name == self.current_model_name and \
                self._last_set_system_instruction == self.system_instruction and \
                not force_refresh:
                    model_needs_refresh = False
        
        if model_needs_refresh:
            logger.info(f"Initializing/Refreshing Gemini Model. Name: {self.current_model_name}. System Instruction: '{self.system_instruction}'")
            self.generative_model = genai.GenerativeModel(
                model_name=self.current_model_name,
                system_instruction=self.system_instruction
            )
            self._last_set_system_instruction = self.system_instruction
            logger.debug(f"Gemini Model object re-created. Model name: {self.generative_model.model_name}")
        
        return self.generative_model

    # ---------------------------------------------------------------------
    # Public API (OpenAI-style shim)
    # ---------------------------------------------------------------------
    async def initialize(self) -> None:
        """No-op placeholder for compatibility with facade."""
        if self.system_instruction:
            self._get_model()
        return None

    async def create_assistant(
        self, name: str, instructions: str, model: str
    ) -> tuple[dict[str, Any], str]:
        self.system_instruction = instructions
        self.current_model_name = model # Update current model if specified directly
        
        # Update fallback status based on the new model
        if self.pro_model_name and self.flash_model_name:
            if self.current_model_name == self.pro_model_name:
                self.is_on_fallback_model = False
            elif self.current_model_name == self.flash_model_name:
                self.is_on_fallback_model = True
        
        self._get_model(force_refresh=True) # Ensure model object reflects new instructions/model

        assistant_config = {
            "id": self.local_assistant_id, "name": name,
            "instructions": instructions, "model": self.current_model_name,
            "object": "gemini_assistant_config",
        }
        thread_id = await self.create_thread()
        logger.info(f"Gemini assistant config created/updated: {name}, Model: {self.current_model_name}")
        return assistant_config, thread_id

    async def create_thread(self) -> str:
        thread_id = str(uuid.uuid4())
        # Ensure the model object is current before starting a chat
        active_model = self._get_model()
        self.threads[thread_id] = active_model.start_chat(history=[])
        self.history[thread_id] = []
        self.thread_id = thread_id
        logger.debug(f"Created new Gemini thread {thread_id} with model {active_model.model_name}")
        return thread_id
    
    async def delete_thread(self, thread_id: str) -> bool:
        """Removes the in-memory thread data."""
        if not thread_id:
            logger.warning("No Gemini thread_id provided to delete.")
            return False
        
        deleted = False
        if thread_id in self.threads:
            del self.threads[thread_id]
            deleted = True
        if thread_id in self.history:
            del self.history[thread_id]
            deleted = True
            
        if deleted:
            logger.info(f"Cleaned up in-memory data for Gemini thread '{thread_id}'.")
        return deleted

    def _log_message(self, thread_id: str, role: str, content: str, annotations: list[Any] = None) -> None:
        self.history.setdefault(thread_id, []).append({
            "role": role, "content": content,
            "annotations": annotations or [],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    @backoff.on_exception(backoff.expo, GEMINI_RETRYABLE_EXCEPTIONS, max_tries=3)
    async def _send_message_with_fallback_handling(self, chat_session: genai.ChatSession, message_content: str, thread_id: str) -> GenerateContentResponse:
        try:
            return await chat_session.send_message_async(message_content)
        except google_exceptions.ResourceExhausted as e:
            logger.warning(f"ResourceExhausted for {self.current_model_name} in thread {thread_id}: {e}")
            can_fallback = (
                "free quota tier" in str(e).lower() and # Check specific error type
                self.current_model_name == self.pro_model_name and
                self.flash_model_name and
                not self.is_on_fallback_model # Not already on fallback
            )
            if can_fallback:
                logger.info(f"Attempting fallback from Pro model {self.pro_model_name} to Flash model {self.flash_model_name} for thread {thread_id}.")
                self.current_model_name = self.flash_model_name
                self.is_on_fallback_model = True
                
                # Re-initialize the underlying generative_model instance for future use
                self._get_model(force_refresh=True)
                history_for_new_session = []
                if thread_id in self.history:
                    for msg_log in self.history[thread_id]:
                        history_for_new_session.append({'role': 'user' if msg_log['role'] == 'user' else 'model', 'parts': [msg_log['content']]})


                logger.info(f"Re-creating chat session for thread {thread_id} with new model {self.current_model_name} and {len(history_for_new_session)} history entries.")
                new_chat_session = self._get_model().start_chat(history=history_for_new_session)
                self.threads[thread_id] = new_chat_session # Update the session for the thread
                
                logger.info(f"Retrying message on fallback model {self.current_model_name} for thread {thread_id}.")
                return await new_chat_session.send_message_async(message_content)
            else:
                raise
        except Exception as e:
            logger.error(f"Failed to send message after retries with {self.current_model_name}: {e}")
            raise

    async def submit_message_to_assistant(
        self, message_content: str, thread_id: Optional[str] = None
    ) -> dict[str, Any]:
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id or active_thread_id not in self.threads:
            raise ValueError(f"Invalid or missing thread ID: {active_thread_id}. Available: {list(self.threads.keys())}")

        self._log_message(active_thread_id, "user", message_content)
        chat = self.threads[active_thread_id]
        
        response = await self._send_message_with_fallback_handling(chat, message_content, active_thread_id)
        
        self._log_message(active_thread_id, "assistant", response.text)

        run_id = str(uuid.uuid4())
        self.last_run = {
            "id": run_id, "thread_id": active_thread_id,
            "assistant_id": self.local_assistant_id, "status": "completed",
            "model": self.current_model_name, # Reflect model used, potentially fallback
            "created_at": int(datetime.now(timezone.utc).timestamp()),
        }
        return self.last_run

    async def get_response_messages(self, thread_id: Optional[str] = None) -> list[dict[str, Any]]:
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id:
             raise ValueError("No thread ID specified or active.")
        messages: list[dict[str, Any]] = []
        for idx, msg_log in enumerate(self.history.get(active_thread_id, [])):
            messages.append({
                "id": f"msg_{active_thread_id}_{idx}", "object": "thread.message",
                "created_at": int(datetime.fromisoformat(msg_log["timestamp"]).timestamp()),
                "thread_id": active_thread_id, "role": msg_log["role"],
                "content": [{"type": "text", "text": {"value": msg_log["content"], "annotations": msg_log["annotations"]}}],
                "assistant_id": self.local_assistant_id if msg_log["role"] == "assistant" else None,
                "run_id": self.last_run["id"] if self.last_run and msg_log["role"] == "assistant" and self.last_run.get("thread_id") == active_thread_id else None,
                "file_ids": [], "metadata": {},
            })
        return messages

    async def wait_on_run(self, run: dict[str, Any], thread_id: Optional[str] = None) -> dict[str, Any]:
        # Gemini responses are synchronous in this shim, so run is already "completed".
        logger.debug(f"Gemini wait_on_run called for run {run.get('id')}, returning immediately.")
        return run

    async def upload_file_to_assistant(self, path_to_file: str) -> dict[str, Any]:
        """Upload a file to Google storage for later retrieval."""
        filename = os.path.basename(path_to_file)
        file_obj = genai.upload_file(path=path_to_file, display_name=filename)
        file_id = file_obj.name
        self.files[file_id] = file_obj
        return {
            "id": file_id,
            "object": "file",
            "bytes": os.path.getsize(path_to_file),
            "created_at": int(file_obj.create_time.timestamp()),
            "filename": filename,
            "purpose": "assistants",
            "status": "processed",
            "uri": file_obj.uri,
        }

    async def update_assistant_files(
        self, assistant_id: str, file_ids: list[str], tools: Optional[list[dict[str, Any]]] = None
    ) -> dict[str, Any]:
        """Store file and tool references; Gemini uses them at prompt time."""
        return {
            "id": assistant_id,
            "instructions": self.system_instruction,
            "model": self.current_model_name,
            "file_ids_associated": file_ids,
            "tools_configured": tools,
            "object": "gemini_assistant_config",
        }

    async def update_assistant_prompt(self, assistant_id: str, prompt: str) -> dict[str, Any]:
        # assistant_id is local_assistant_id for Gemini
        if self.local_assistant_id != assistant_id:
            logger.warning(f"Attempt to update prompt for non-matching assistant_id: {assistant_id} (expected {self.local_assistant_id})")
        
        self.system_instruction = prompt
        self._get_model(force_refresh=True) # Recreate model with new instructions
        logger.info(f"Gemini assistant ({self.local_assistant_id}) system instruction updated.")
        return {
            "id": self.local_assistant_id, "instructions": prompt,
            "model": self.current_model_name, "object": "gemini_assistant_config",
        }

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------
    def extract_message_content(self, messages: list[dict[str, Any]]) -> list[tuple[str, list[Any]]]:
        """Return (text, annotations) pairs for given messages."""
        extracted: list[tuple[str, list[Any]]] = []
        for message in messages:
            for block in message.get("content", []):
                if block.get("type") == "text":
                    text = block["text"].get("value", "")
                    annotations = block["text"].get("annotations", [])
                    extracted.append((text, annotations))
        return extracted

    def get_latest_message_content(
        self, messages: list[dict[str, Any]]
    ) -> Optional[tuple[str, list[Any]]]:
        """Return content of the last message, if any."""
        if not messages:
            return None
        return self.extract_message_content([messages[-1]])[0]

    def save_conversation_to_file(
        self, thread_id: Optional[str] = None, output_dir: Optional[str] = None
    ) -> None:
        """Save conversation history to *output_dir*/conversation_*.json."""
        thread_id = thread_id or self.thread_id
        if thread_id not in self.history:
            return
        output_dir = output_dir or os.path.join(
            os.path.dirname(__file__), "conversations", "assistant"
        )
        os.makedirs(output_dir, exist_ok=True)
        filename = datetime.now(timezone.utc).strftime(
            f"conversation_gemini_{thread_id}_%Y%m%dT%H%M%SZ.json"
        )
        with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as fh:
            json.dump(self.history[thread_id], fh, ensure_ascii=False, indent=2)

    async def delete_assistant(self) -> bool:
        """Reset system instructions and model."""
        self.system_instruction = None
        self.generative_model = None
        logger.info(f"Gemini assistant configuration ({self.local_assistant_id}) has been reset.")
        return True
