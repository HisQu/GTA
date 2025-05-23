import os
import json
import uuid
import logging
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional, Tuple

import backoff
import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

logger = logging.getLogger(__name__)

# Exceptions that merit a retry via backoff
GEMINI_RETRYABLE_EXCEPTIONS = (
    google_exceptions.ResourceExhausted,
    google_exceptions.DeadlineExceeded,
    google_exceptions.ServiceUnavailable,
    google_exceptions.InternalServerError,
)


class GeminiAssistantImplementation:
    """Light‑weight wrapper mimicking the OpenAI Assistants interface for Google Gemini."""

    def __init__(self, api_key: str, model_name: str, assistant_id: Optional[str] = None):
        genai.configure(api_key=api_key)
        self.model_name = model_name
        self.local_assistant_id = assistant_id or str(uuid.uuid4())

        self.system_instruction: Optional[str] = None
        self.generative_model: Optional[genai.GenerativeModel] = None

        self.threads: Dict[str, genai.ChatSession] = {}
        self.history: Dict[str, List[Dict[str, Any]]] = {}
        self.current_thread_id: Optional[str] = None
        self.last_run: Optional[Dict[str, Any]] = None
        self.files: Dict[str, Any] = {}

    # ---------------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------------
    def _model(self) -> genai.GenerativeModel:
        """Return an initialized generative model, creating it on demand."""
        if self.generative_model and self.generative_model.system_instruction == self.system_instruction:
            return self.generative_model
        self.generative_model = genai.GenerativeModel(
            model_name=self.model_name, system_instruction=self.system_instruction
        )
        return self.generative_model

    # ---------------------------------------------------------------------
    # Public API (OpenAI‑style shim)
    # ---------------------------------------------------------------------
    async def initialize(self) -> None:
        """No‑op placeholder for compatibility with facade."""
        return None

    async def create_assistant(
        self, name: str, instructions: str, model: str
    ) -> Tuple[Dict[str, Any], str]:
        """Set system instructions and create an initial chat thread."""
        self.system_instruction = instructions
        assistant = {
            "id": self.local_assistant_id,
            "name": name,
            "instructions": instructions,
            "model": self.model_name,
            "object": "gemini_assistant_config",
        }
        thread_id = await self.create_thread()
        return assistant, thread_id

    async def create_thread(self) -> str:
        """Start a new chat session and return its thread ID."""
        thread_id = str(uuid.uuid4())
        self.threads[thread_id] = self._model().start_chat(history=[])
        self.history[thread_id] = []
        self.current_thread_id = thread_id
        return thread_id

    def _log_message(self, thread_id: str, role: str, content: str, annotations: List[Any] = None) -> None:
        self.history.setdefault(thread_id, []).append(
            {
                "role": role,
                "content": content,
                "annotations": annotations or [],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    @backoff.on_exception(backoff.expo, GEMINI_RETRYABLE_EXCEPTIONS, max_tries=5)
    async def submit_message_to_assistant(
        self, message_content: str, thread_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Send a message and return a simulated OpenAI Run object."""
        thread_id = thread_id or self.current_thread_id
        if thread_id not in self.threads:
            raise ValueError("Invalid thread ID")

        self._log_message(thread_id, "user", message_content)
        chat = self.threads[thread_id]
        response = await chat.send_message_async(message_content)
        self._log_message(thread_id, "assistant", response.text)

        run_id = str(uuid.uuid4())
        self.last_run = {
            "id": run_id,
            "thread_id": thread_id,
            "assistant_id": self.local_assistant_id,
            "status": "completed",
            "model": self.model_name,
            "created_at": int(datetime.utcnow().timestamp()),
        }
        return self.last_run

    async def get_response_messages(self, thread_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return message history formatted like OpenAI thread messages."""
        thread_id = thread_id or self.current_thread_id
        messages: List[Dict[str, Any]] = []
        for idx, msg in enumerate(self.history.get(thread_id, [])):
            messages.append(
                {
                    "id": f"msg_{thread_id}_{idx}",
                    "object": "thread.message",
                    "created_at": int(datetime.fromisoformat(msg["timestamp"]).timestamp()),
                    "thread_id": thread_id,
                    "role": msg["role"],
                    "content": [
                        {
                            "type": "text",
                            "text": {"value": msg["content"], "annotations": msg["annotations"]},
                        }
                    ],
                    "assistant_id": self.local_assistant_id if msg["role"] == "assistant" else None,
                    "run_id": self.last_run["id"] if msg["role"] == "assistant" else None,
                    "file_ids": [],
                    "metadata": {},
                }
            )
        return messages

    async def wait_on_run(
        self, run: Dict[str, Any], thread: Optional[Any] = None
    ) -> Dict[str, Any]:
        """Gemini responds synchronously; simply return the run dict."""
        return run

    async def upload_file_to_assistant(self, path_to_file: str) -> Dict[str, Any]:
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
        self, assistant_id: str, file_ids: List[str], tools: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Store file and tool references; Gemini uses them at prompt time."""
        return {
            "id": assistant_id,
            "instructions": self.system_instruction,
            "model": self.model_name,
            "file_ids_associated": file_ids,
            "tools_configured": tools,
            "object": "gemini_assistant_config",
        }

    async def update_assistant_prompt(self, assistant_id: str, prompt: str) -> Dict[str, Any]:
        """Replace the system prompt and recreate the model."""
        self.system_instruction = prompt
        self._model()
        return {
            "id": assistant_id,
            "instructions": prompt,
            "model": self.model_name,
            "object": "gemini_assistant_config",
        }

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------
    def extract_message_content(self, messages: List[Dict[str, Any]]) -> List[Tuple[str, List[Any]]]:
        """Return (text, annotations) pairs for given messages."""
        extracted: List[Tuple[str, List[Any]]] = []
        for message in messages:
            for block in message.get("content", []):
                if block.get("type") == "text":
                    text = block["text"].get("value", "")
                    annotations = block["text"].get("annotations", [])
                    extracted.append((text, annotations))
        return extracted

    def get_latest_message_content(
        self, messages: List[Dict[str, Any]]
    ) -> Optional[Tuple[str, List[Any]]]:
        """Return content of the last message, if any."""
        if not messages:
            return None
        return self.extract_message_content([messages[-1]])[0]

    def save_conversation_to_file(
        self, thread_id: Optional[str] = None, output_dir: Optional[str] = None
    ) -> None:
        """Save conversation history to *output_dir*/conversation_*.json."""
        thread_id = thread_id or self.current_thread_id
        if thread_id not in self.history:
            return
        output_dir = output_dir or os.path.join(
            os.path.dirname(__file__), "conversations", "assistant"
        )
        os.makedirs(output_dir, exist_ok=True)
        filename = datetime.utcnow().strftime(
            f"conversation_gemini_{thread_id}_%Y%m%dT%H%M%SZ.json"
        )
        with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as fh:
            json.dump(self.history[thread_id], fh, ensure_ascii=False, indent=2)

    async def delete_assistant(self) -> bool:
        """Reset system instructions and model."""
        self.system_instruction = None
        self.generative_model = None
        return True
