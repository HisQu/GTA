import os
import json
import uuid
import logging
from datetime import datetime, timezone
from typing import Any, Optional, List, Dict

import backoff
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError

logger = logging.getLogger(__name__)


def _giveup_gemini(exc: Exception) -> bool:
    """Return ``True`` to stop retrying (i.e. the error is *not* transient).

    Retry policy:
    - ``ServerError`` (5xx, including 503 Service Unavailable) → always retry.
    - ``ClientError`` with HTTP 429 (ResourceExhausted / quota) → retry.
    - Any other ``ClientError`` (401, 400, …) → give up immediately.
    - Unknown exceptions that look transient from their message → retry.
    - Everything else → give up.
    """
    if isinstance(exc, ServerError):
        return False  # 5xx is always transient – retry
    if isinstance(exc, ClientError):
        return exc.code != 429  # only retry quota/rate-limit errors
    # Fallback: inspect the string representation for SDK versions that do
    # not surface typed exceptions consistently.
    msg = str(exc).lower()
    retryable_patterns = (
        "503", "service unavailable", "unavailable",
        "429", "resource has been exhausted", "quota exceeded", "rate limit",
    )
    return not any(k in msg for k in retryable_patterns)


def _log_gemini_backoff(details: dict) -> None:
    logger.warning(
        "Gemini transient error (attempt %d, %.1fs elapsed): %s — retrying in %.1fs",
        details["tries"],
        details["elapsed"],
        details.get("exception"),
        details["wait"],
    )

class GeminiAssistantImplementation:
    """
    Updated wrapper using the new Google GenAI SDK (v1.0+).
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
        """
        Parameters
        ----------
        max_retries:
            Maximum total number of attempts (initial attempt + retries).
            E.g. ``3`` means 1 initial call and up to 2 automatic retries.
        retry_max_wait:
            Maximum seconds to wait between consecutive retry attempts.
        """
        # Initialize the new Client. This is the entry point for all v1.0 interactions.
        self.client = genai.Client(api_key=api_key)
        
        self.initial_model_name = model_name
        self.current_model_name = model_name
        # If no ID is provided, generate one to track this specific configuration instance
        self.local_assistant_id = assistant_id or str(uuid.uuid4())

        self.pro_model_name = pro_model_name
        self.flash_model_name = flash_model_name
        # Determine if we are starting in a fallback state (using Flash when Pro was requested)
        self.is_on_fallback_model = (self.current_model_name == self.flash_model_name and self.pro_model_name is not None)
        
        self.system_instruction: Optional[str] = None
        
        # In-memory storage for conversation history and files
        self.history: dict[str, list[dict[str, Any]]] = {}
        self.thread_id: Optional[str] = None
        self.last_run: Optional[dict[str, Any]] = None
        self.files: dict[str, Any] = {}
        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait

    # ---------------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------------
    def _get_generation_config(self) -> types.GenerateContentConfig:
        """
        Builds the configuration object for content generation.
        System instructions are now passed here rather than at model initialization.
        """
        return types.GenerateContentConfig(
            system_instruction=self.system_instruction,
            temperature=1.0, 
        )

    def _get_history_for_sdk(self, thread_id: str) -> List[types.Content]:
        """
        Converts internal dictionary history into SDK-compatible Content objects.
        Handles the mapping of 'assistant' role to Gemini's 'model' role.
        """
        sdk_history = []
        for msg in self.history.get(thread_id, []):
             # Gemini API expects 'model' for the AI's role, not 'assistant'
             role = 'model' if msg['role'] == 'assistant' else 'user'
             sdk_history.append(types.Content(
                 role=role,
                 parts=[types.Part(text=msg['content'])]
             ))
        return sdk_history

    # ---------------------------------------------------------------------
    # Public API (OpenAI-style shim)
    # ---------------------------------------------------------------------
    async def initialize(self) -> None:
        """No-op for Gemini as we do not maintain a remote assistant object."""
        pass

    async def create_assistant(
        self, name: str, instructions: str, model: str
    ) -> tuple[dict[str, Any], str]:
        """
        Sets up the local configuration for the assistant.
        Returns a config dict and a new thread ID to match the Facade's expectations.
        """
        self.system_instruction = instructions
        self.current_model_name = model
        
        # Reset fallback status if the model is being explicitly set
        if self.pro_model_name and self.flash_model_name:
            if self.current_model_name == self.pro_model_name:
                self.is_on_fallback_model = False
            elif self.current_model_name == self.flash_model_name:
                self.is_on_fallback_model = True

        assistant_config = {
            "id": self.local_assistant_id, "name": name,
            "instructions": instructions, "model": self.current_model_name,
            "object": "gemini_assistant_config",
        }
        thread_id = await self.create_thread()
        logger.info(f"Gemini assistant config created: {name}, Model: {self.current_model_name}")
        return assistant_config, thread_id

    async def create_thread(self) -> str:
        """Generates a new Thread ID and initializes its history buffer."""
        thread_id = str(uuid.uuid4())
        self.history[thread_id] = []
        self.thread_id = thread_id
        logger.debug(f"Created new Gemini thread {thread_id}")
        return thread_id
    
    async def delete_thread(self, thread_id: str) -> bool:
        """Cleans up the local history buffer for the given thread."""
        if thread_id in self.history:
            del self.history[thread_id]
            return True
        return False

    def _log_message(self, thread_id: str, role: str, content: str, annotations: list = None) -> None:
        """Appends a message to the internal history log."""
        self.history.setdefault(thread_id, []).append({
            "role": role, "content": content,
            "annotations": annotations or [],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    async def submit_message_to_assistant(
        self, message_content: str, thread_id: Optional[str] = None
    ) -> dict[str, Any]:
        """
        Sends a message to Gemini using the full conversation history context.
        Implements fallback logic if the primary model is exhausted/unavailable.
        """
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id:
             raise ValueError("No active thread")

        # 1. Build the full context BEFORE the retry loop so that history is not
        #    duplicated when the inner call is retried.
        new_content = types.Content(
            role="user", parts=[types.Part(text=message_content)]
        )
        # Include existing history (SDK format) + new user message
        full_contents = self._get_history_for_sdk(active_thread_id) + [new_content]

        async def _do_generate(model_name: str) -> Any:
            """Inner coroutine – wrapped with backoff below."""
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
            # Check for Resource Exhaustion to trigger Pro → Flash fallback.
            # Use typed exception check; fall back to string check for un-typed SDK errors.
            is_quota_error = (isinstance(e, ClientError) and e.code == 429) or (
                not isinstance(e, (ClientError, ServerError))
                and ("429" in str(e) or "resource has been exhausted" in str(e).lower())
            )
            if is_quota_error:
                logger.warning(f"ResourceExhausted for {self.current_model_name}: {e}")

                if (
                    self.current_model_name == self.pro_model_name
                    and self.flash_model_name
                    and not self.is_on_fallback_model
                ):
                    logger.info(f"Switching to fallback model: {self.flash_model_name}")
                    self.current_model_name = self.flash_model_name
                    self.is_on_fallback_model = True

                    # Recursive retry with the new model
                    return await self.submit_message_to_assistant(message_content, active_thread_id)

            logger.error(f"Gemini API Error: {e}")
            raise

        response_text = response.text

        # 2. Log messages only after a successful call to avoid duplicates.
        self._log_message(active_thread_id, "user", message_content)
        self._log_message(active_thread_id, "assistant", response_text)

        # 3. Create a Mock Run object for Facade compatibility
        run_id = str(uuid.uuid4())
        self.last_run = {
            "id": run_id, "thread_id": active_thread_id,
            "assistant_id": self.local_assistant_id, "status": "completed",
            "model": self.current_model_name,
            "created_at": int(datetime.now(timezone.utc).timestamp()),
        }
        return self.last_run

    async def get_response_messages(self, thread_id: Optional[str] = None) -> list[dict[str, Any]]:
       """
       Returns the conversation history formatted as OpenAI-style Message objects.
       Used by the Facade to extract content consistently across providers.
       """
       active_thread_id = thread_id or self.thread_id
       messages = []
       for idx, msg_log in enumerate(self.history.get(active_thread_id, [])):
            messages.append({
                "id": f"msg_{active_thread_id}_{idx}", "object": "thread.message",
                "role": msg_log["role"],
                # Wrap content in the structure OpenAI expects (list of blocks)
                "content": [{"type": "text", "text": {"value": msg_log["content"], "annotations": []}}]
            })
       return messages

    async def wait_on_run(self, run: dict[str, Any], thread_id: Optional[str] = None) -> dict[str, Any]:
        """Gemini is synchronous, so the run is always complete immediately."""
        return run

    async def upload_file_to_assistant(self, path_to_file: str) -> dict[str, Any]:
        """Uploads a file to Google GenAI File API."""
        if not os.path.exists(path_to_file):
            raise FileNotFoundError(f"File not found: {path_to_file}")

        filename = os.path.basename(path_to_file)
        # Using the new SDK's files.upload method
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
        """
        Stores file and tool references. 
        Note: Currently these are stored but strict injection into 'generate_content' 
        depends on specific tool implementations (e.g. adding file URIs to contents).
        """
        return {
            "id": assistant_id,
            "instructions": self.system_instruction,
            "model": self.current_model_name,
            "file_ids_associated": file_ids,
            "tools_configured": tools,
            "object": "gemini_assistant_config",
        }

    async def update_assistant_prompt(self, assistant_id: str, prompt: str) -> dict[str, Any]:
        """Updates the system instruction for future requests."""
        if self.local_assistant_id != assistant_id:
            logger.warning(f"ID mismatch in update_prompt: {assistant_id} != {self.local_assistant_id}")
        
        self.system_instruction = prompt
        logger.info(f"Gemini assistant ({self.local_assistant_id}) system instruction updated.")
        return {
            "id": self.local_assistant_id, "instructions": prompt,
            "model": self.current_model_name, "object": "gemini_assistant_config",
        }

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------
    def extract_message_content(self, messages: list[dict[str, Any]]) -> list[tuple[str, list[Any]]]:
        """Helper to parse the mocked message objects."""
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
        if not messages:
            return None
        return self.extract_message_content([messages[-1]])[0]

    def save_conversation_to_file(
        self, thread_id: Optional[str] = None, output_dir: Optional[str] = None
    ) -> None:
        """Dumps conversation history to JSON for debugging/logging."""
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
        """Resets the local configuration."""
        self.system_instruction = None
        logger.info(f"Gemini assistant configuration ({self.local_assistant_id}) has been reset.")
        return True
    
    async def close(self):
        """
        Closes the client. 
        Note: The Google GenAI SDK v1 may manage connections implicitly, 
        but we define this for interface consistency.
        """
        # The genai.Client usually doesn't require an async close, 
        # but if we used an async transport explicitly we would close it here.
        # For now, this is a placeholder to satisfy the Facade.
        pass