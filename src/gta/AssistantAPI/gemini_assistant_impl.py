import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import backoff
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError

from gta.AssistantAPI.run_result import RunResult

logger = logging.getLogger(__name__)


def _giveup_gemini(exc: Exception) -> bool:
    """Return True to stop retrying (i.e. error is not transient)."""
    if isinstance(exc, ServerError):
        return False
    if isinstance(exc, ClientError):
        return exc.code != 429
    msg = str(exc).lower()
    retryable_patterns = (
        "503",
        "service unavailable",
        "unavailable",
        "429",
        "resource has been exhausted",
        "quota exceeded",
        "rate limit",
    )
    return not any(k in msg for k in retryable_patterns)


def _log_gemini_backoff(details: dict) -> None:
    logger.warning(
        "Gemini transient error (attempt %d, %.1fs elapsed): %s - retrying in %.1fs",
        details["tries"],
        details["elapsed"],
        details.get("exception"),
        details["wait"],
    )


class GeminiAssistantImplementation:
    """
    Updated wrapper using the Google GenAI SDK.
    Mimics the OpenAI Assistants interface while managing state locally.
    """

    def __init__(
        self,
        api_key: str,
        model_name: str,
        assistant_id: Optional[str] = None,
        pro_model_name: Optional[str] = None,
        flash_model_name: Optional[str] = None,
        *,
        max_retries: int = 3,
        retry_max_wait: float = 60.0,
    ):
        self.client = genai.Client(api_key=api_key)
        self.initial_model_name = model_name
        self.current_model_name = model_name
        self.local_assistant_id = assistant_id or str(uuid.uuid4())

        self.pro_model_name = pro_model_name
        self.flash_model_name = flash_model_name
        self.is_on_fallback_model = (
            self.current_model_name == self.flash_model_name and self.pro_model_name is not None
        )

        self.system_instruction: Optional[str] = None
        self.history: dict[str, list[dict[str, Any]]] = {}
        self.thread_id: Optional[str] = None
        self.last_run: Optional[RunResult] = None
        self.files: dict[str, Any] = {}
        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait

    def _get_generation_config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=self.system_instruction,
            temperature=1.0,
        )

    def _get_history_for_sdk(self, thread_id: str) -> list[types.Content]:
        sdk_history = []
        for msg in self.history.get(thread_id, []):
            role = "model" if msg["role"] == "assistant" else "user"
            sdk_history.append(types.Content(role=role, parts=[types.Part(text=msg["content"])]))
        return sdk_history

    async def initialize(self) -> None:
        pass

    async def create_assistant(self, name: str, instructions: str, model: str) -> tuple[dict[str, Any], str]:
        self.system_instruction = instructions
        self.current_model_name = model

        if self.pro_model_name and self.flash_model_name:
            if self.current_model_name == self.pro_model_name:
                self.is_on_fallback_model = False
            elif self.current_model_name == self.flash_model_name:
                self.is_on_fallback_model = True

        assistant_config = {
            "id": self.local_assistant_id,
            "name": name,
            "instructions": instructions,
            "model": self.current_model_name,
            "object": "gemini_assistant_config",
        }
        thread_id = await self.create_thread()
        logger.info("Gemini assistant config created: %s, Model: %s", name, self.current_model_name)
        return assistant_config, thread_id

    async def create_thread(self) -> str:
        thread_id = str(uuid.uuid4())
        self.history[thread_id] = []
        self.thread_id = thread_id
        logger.debug("Created new Gemini thread %s", thread_id)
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

    async def submit_message_to_assistant(self, message_content: str, thread_id: Optional[str] = None) -> RunResult:
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id:
            raise ValueError("No active thread")

        new_content = types.Content(role="user", parts=[types.Part(text=message_content)])
        full_contents = self._get_history_for_sdk(active_thread_id) + [new_content]

        async def _do_generate(model_name: str) -> Any:
            return await self.client.aio.models.generate_content(
                model=model_name,
                contents=full_contents,
                config=self._get_generation_config(),
            )

        @backoff.on_exception(
            backoff.expo,
            Exception,
            max_tries=self.max_retries,
            max_value=self.retry_max_wait,
            giveup=_giveup_gemini,
            on_backoff=_log_gemini_backoff,
        )
        async def _call_with_retry() -> Any:
            return await _do_generate(self.current_model_name)

        try:
            response = await _call_with_retry()
        except Exception as e:
            is_quota_error = (isinstance(e, ClientError) and e.code == 429) or (
                not isinstance(e, (ClientError, ServerError))
                and ("429" in str(e) or "resource has been exhausted" in str(e).lower())
            )
            if is_quota_error:
                logger.warning("ResourceExhausted for %s: %s", self.current_model_name, e)
                if (
                    self.current_model_name == self.pro_model_name
                    and self.flash_model_name
                    and not self.is_on_fallback_model
                ):
                    logger.info("Switching to fallback model: %s", self.flash_model_name)
                    self.current_model_name = self.flash_model_name
                    self.is_on_fallback_model = True
                    return await self.submit_message_to_assistant(message_content, active_thread_id)
            logger.error("Gemini API Error: %s", e)
            raise

        response_text = response.text
        self._log_message(active_thread_id, "user", message_content)
        self._log_message(active_thread_id, "assistant", response_text)

        self.last_run = RunResult(
            id=str(uuid.uuid4()),
            status="completed",
            model=self.current_model_name,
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
        if not os.path.exists(path_to_file):
            raise FileNotFoundError(f"File not found: {path_to_file}")
        filename = os.path.basename(path_to_file)
        file_obj = self.client.files.upload(file=path_to_file, config=types.UploadFileConfig(display_name=filename))
        self.files[file_obj.name] = file_obj
        return {
            "id": file_obj.name,
            "object": "file",
            "bytes": os.path.getsize(path_to_file),
            "created_at": int(datetime.now(timezone.utc).timestamp()),
            "filename": filename,
            "uri": file_obj.uri,
        }

    async def update_assistant_files(
        self, assistant_id: str, file_ids: list[str], tools: Optional[list[dict[str, Any]]] = None
    ) -> dict[str, Any]:
        return {
            "id": assistant_id,
            "instructions": self.system_instruction,
            "model": self.current_model_name,
            "file_ids_associated": file_ids,
            "tools_configured": tools,
            "object": "gemini_assistant_config",
        }

    async def update_assistant_prompt(self, assistant_id: str, prompt: str) -> dict[str, Any]:
        if self.local_assistant_id != assistant_id:
            logger.warning("ID mismatch in update_prompt: %s != %s", assistant_id, self.local_assistant_id)
        self.system_instruction = prompt
        logger.info("Gemini assistant (%s) system instruction updated.", self.local_assistant_id)
        return {
            "id": self.local_assistant_id,
            "instructions": prompt,
            "model": self.current_model_name,
            "object": "gemini_assistant_config",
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
        filename = datetime.now(timezone.utc).strftime(f"conversation_gemini_{thread_id}_%Y%m%dT%H%M%SZ.json")
        with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as fh:
            json.dump(self.history[thread_id], fh, ensure_ascii=False, indent=2)

    async def delete_assistant(self) -> bool:
        self.system_instruction = None
        logger.info("Gemini assistant configuration (%s) has been reset.", self.local_assistant_id)
        return True

    async def close(self) -> None:
        pass
