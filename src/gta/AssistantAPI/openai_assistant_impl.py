# src/gta/AssistantAPI/openai_assistant_impl.py
from __future__ import annotations

import asyncio
import json
import logging
import os
import hashlib
from datetime import datetime, timezone
from typing import Any, Optional, List, Dict

import backoff
from openai import APIConnectionError, AsyncOpenAI, BadRequestError, InternalServerError, RateLimitError
from openai.types.file_object import FileObject

logger = logging.getLogger(__name__)

# All transient OpenAI errors worth retrying automatically.
_OPENAI_RETRYABLE = (RateLimitError, InternalServerError, APIConnectionError)


def _log_openai_backoff(details: dict) -> None:
    logger.warning(
        "OpenAI transient error (attempt %d, %.1fs elapsed): %s — retrying in %.1fs",
        details["tries"],
        details["elapsed"],
        details.get("exception"),
        details["wait"],
    )

class OpenAIResponseWrapper:
    """
    Compatibility layer: Makes a new 'Response' object look like an old 'Run' object.
    This ensures 'wait_for_run_completion' in the facade works without changes.
    """
    def __init__(self, response_obj: Any):
        self._response = response_obj
        self.id = response_obj.id
        self.status = response_obj.status
        self.model = response_obj.model
        self.usage = getattr(response_obj, 'usage', None)
        # Store output for immediate access if needed
        self.output = getattr(response_obj, 'output', [])

class OpenAIAssistantImplementation:
    """
    Modern implementation using the OpenAI Responses API (2026).
    
    Architecture:
    - Manages 'Assistant' configuration (instructions, tools, files) locally.
    - Uses 'Conversations' for thread state.
    - Uses 'Responses' for generation.
    - Implements Prompt Caching for cost efficiency.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(
        self,
        api_key: str,
        assistant_id: Optional[str] = None,
        *,
        max_retries: int = 5,
        retry_max_wait: float = 60.0,
    ):
        """
        Parameters
        ----------
        max_retries:
            Maximum total number of attempts (initial attempt + retries).
            E.g. ``5`` means 1 initial call and up to 4 automatic retries.
        retry_max_wait:
            Maximum seconds to wait between consecutive retry attempts.
        """
        self.client = AsyncOpenAI(api_key=api_key)
        
        # Virtual Assistant ID: In the new API, "Assistants" are often just 
        # configurations. We generate a local ID if one isn't provided.
        self.assistant_id = assistant_id or f"local_asst_{os.urandom(4).hex()}"
        
        # Configuration State (The "Assistant" Brain)
        self.current_model: str = "gpt-4o"
        self.system_instructions: Optional[str] = None
        self.tools_config: List[Dict[str, Any]] = []
        self.attached_file_ids: List[str] = []
        
        # Session State (The "Thread" Context)
        self.thread_id: Optional[str] = None  # Maps to OpenAI Conversation ID
        self.last_response_wrapper: Optional[OpenAIResponseWrapper] = None
        
        # Local History Mirror:
        # We keep a local copy of messages to allow fast 'get_latest_response' 
        # without needing expensive API list calls.
        self.history: Dict[str, List[Dict[str, Any]]] = {}

        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait

    @property
    def assistant(self) -> Any:
        """
        Returns a mock object representing the assistant's current configuration.
        Required for backward compatibility with the Facade's access to self.impl.assistant.
        """
        return type('AssistantMock', (), {
            'id': self.assistant_id,
            'model': self.current_model,
            'instructions': self.system_instructions,
            'name': 'Virtual Assistant',
            'tools': self.tools_config,
            'file_ids': self.attached_file_ids
        })()

    # ------------------------------------------------------------------
    # Assistant Lifecycle
    # ------------------------------------------------------------------
    async def initialize(self) -> None:
        """
        No-op for the new API as we manage state locally.
        """
        if self.assistant_id:
            logger.info(f"Initialized OpenAI impl with virtual assistant ID {self.assistant_id}")

    async def create_assistant(self, name: str, instructions: str, model: str) -> tuple[Any, Any]:
        """
        Configures the local assistant state and creates the initial conversation.
        """
        self.system_instructions = instructions
        self.current_model = model
        
        logger.info(f"Configured virtual OpenAI assistant {self.assistant_id} ({model})")
        
        # Create the initial thread (Conversation)
        thread_mock = await self.create_thread()
        
        # Return (AssistantObj, ThreadObj)
        return self.assistant, thread_mock

    async def delete_assistant(self) -> bool:
        """Resets local configuration."""
        self.system_instructions = None
        self.attached_file_ids = []
        self.tools_config = []
        logger.info(f"Reset virtual OpenAI assistant {self.assistant_id}")
        return True

    async def update_assistant_prompt(self, instructions: str) -> Any:
        """Updates the stored system instructions."""
        self.system_instructions = instructions
        logger.info(f"Updated instructions for virtual assistant {self.assistant_id}")
        return self.assistant

    # ------------------------------------------------------------------
    # Threads (Conversations)
    # ------------------------------------------------------------------
    async def create_thread(self) -> Any:
        """Creates a new OpenAI Conversation object."""
        try:
            conversation = await self.client.conversations.create()
            self.thread_id = conversation.id
            self.history[self.thread_id] = [] # Init local history
            
            logger.debug(f"Created OpenAI conversation {self.thread_id}")
            return conversation
        except Exception as e:
            logger.error(f"Error creating conversation: {e}")
            raise

    async def delete_thread(self, thread_id: str) -> bool:
        """Clears local history reference."""
        if thread_id in self.history:
            del self.history[thread_id]
        if self.thread_id == thread_id:
            self.thread_id = None
        return True

    # ------------------------------------------------------------------
    # Responses (The Engine)
    # ------------------------------------------------------------------
    def _generate_cache_key(self) -> str:
        """
        Generates a hash of instructions+tools. 
        Used to hit OpenAI's Prompt Cache for cost savings.
        """
        content = f"{self.system_instructions or ''}-{json.dumps(self.tools_config, sort_keys=True)}"
        return hashlib.md5(content.encode()).hexdigest()

    def _log_message(self, thread_id: str, role: str, content: str, annotations: list = None):
        """Updates local history for consistent retrieval."""
        self.history.setdefault(thread_id, []).append({
            "role": role,
            "content": content,
            "annotations": annotations or [],
            "timestamp": datetime.now(timezone.utc).isoformat()
        })

    async def submit_message_to_assistant(self, text: str, thread_id: Optional[str] = None) -> OpenAIResponseWrapper:
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id:
            raise ValueError("No active conversation (thread) ID.")

        # 1. Prepare Inputs BEFORE the retry loop to avoid duplicate history entries.
        input_items: List[Dict[str, Any]] = [{"role": "user", "content": text}]

        # 2. Handle Files (Injection)
        if self.attached_file_ids:
            for fid in self.attached_file_ids:
                input_items.append({
                    "type": "file_search_file" if "pdf" in fid else "image_file",
                    "file_id": fid
                })

        # 3. Prepare Response Parameters
        cache_key = self._generate_cache_key()
        create_kwargs: Dict[str, Any] = {
            "model": self.current_model,
            "conversation": active_thread_id,
            "input": input_items,
            "instructions": self.system_instructions,
            "store": True,
        }

        if self.tools_config:
            create_kwargs["tools"] = self.tools_config

        # 4. Prompt Caching (default enabled)
        create_kwargs["prompt_cache_key"] = cache_key
        create_kwargs["prompt_cache_retention"] = "24h"

        logger.debug(f"Creating response for {active_thread_id} [Model: {self.current_model}] Params: {create_kwargs.keys()}")

        @backoff.on_exception(
            backoff.expo,
            _OPENAI_RETRYABLE,
            max_tries=self.max_retries,
            max_value=self.retry_max_wait,
            on_backoff=_log_openai_backoff,
        )
        async def _call() -> Any:
            try:
                # First attempt: with caching parameters
                return await self.client.responses.create(**create_kwargs)
            except BadRequestError as e:
                # If model doesn't support caching parameters (400), retry without them
                error_msg = str(e).lower()
                if "parameter" in error_msg or "invalid_request_error" in error_msg or "prompt_cache" in error_msg:
                    logger.warning(f"Model {self.current_model} rejected cache params ({e}). Retrying without caching.")
                    create_kwargs.pop("prompt_cache_key", None)
                    create_kwargs.pop("prompt_cache_retention", None)
                    return await self.client.responses.create(**create_kwargs)
                raise  # Re-raise if it's a different 400 error (e.g. content policy)

        try:
            response = await _call()
        except Exception as e:
            logger.error(f"Failed to create response with model {self.current_model}: {e}")
            raise

        # 5. Process Output — log to history only after a successful call.
        self._log_message(active_thread_id, "user", text)
        self.last_response_wrapper = OpenAIResponseWrapper(response)

        if hasattr(response, 'output'):
            for item in response.output:
                if item.type == 'message' and item.role == 'assistant':
                    for content_part in item.content:
                        if content_part.type == 'output_text':
                            text_val = content_part.text
                            if not isinstance(text_val, str):
                                text_val = json.dumps(text_val)

                            self._log_message(
                                active_thread_id,
                                "assistant",
                                text_val,
                                getattr(content_part, 'annotations', [])
                            )

        return self.last_response_wrapper

    async def wait_on_run(self, run_obj: Any = None, thread_id_obj: Optional[str] = None) -> OpenAIResponseWrapper:
        """
        Handles waiting. If the response was created in background mode, we poll.
        Otherwise, we just return the completed wrapper.
        """
        wrapper = run_obj or self.last_response_wrapper
        if not wrapper:
            raise ValueError("No response object to wait on.")
            
        if wrapper.status in ["completed", "failed", "cancelled"]:
            return wrapper

        # Poll if still in progress
        while wrapper.status in ["queued", "in_progress"]:
            await asyncio.sleep(0.5)
            updated_resp = await self.client.responses.retrieve(wrapper.id)
            wrapper = OpenAIResponseWrapper(updated_resp)
        
        self.last_response_wrapper = wrapper
        return wrapper

    # ------------------------------------------------------------------
    # Retrieval & Helpers
    # ------------------------------------------------------------------
    @backoff.on_exception(backoff.expo, _OPENAI_RETRYABLE, max_tries=3)
    async def get_response_messages(self, thread_id: Optional[str] = None) -> list[Any]:
        """
        Returns history in a format that 'extract_message_content' can parse.
        """
        active_thread_id = thread_id or self.thread_id
        if not active_thread_id:
            raise ValueError("No thread_id specified.")
            
        local_msgs = self.history.get(active_thread_id, [])
        
        # Mocking OpenAI Message Objects structure
        mock_messages = []
        for msg in local_msgs:
            # We create a dummy object structure to mimic the SDK's Message object
            content_obj = type('Content', (), {
                'type': 'text',
                'text': type('Text', (), {
                    'value': msg['content'],
                    'annotations': msg['annotations']
                })()
            })()
            
            msg_obj = type('Message', (), {
                'role': msg['role'],
                'content': [content_obj]
            })()
            mock_messages.append(msg_obj)
            
        return mock_messages

    @staticmethod
    def extract_message_content(messages: list[Any]):
        """Parses the mock objects returned by get_response_messages."""
        results: list[tuple[str, list[Any]]] = []
        for msg in messages:
            for block in msg.content:
                if block.type == "text":
                    results.append((block.text.value, block.text.annotations))
        return results

    @staticmethod
    def get_latest_message_content(messages: list[Any]):
        return OpenAIAssistantImplementation.extract_message_content(messages[-1:])[0] if messages else None

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------
    async def upload_file_to_assistant(self, path: str) -> FileObject:
        """Uploads a file to OpenAI (Storage)."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        with open(path, "rb") as fh:
            # Use 'assistants' purpose for broad compatibility
            file_obj = await self.client.files.create(file=fh, purpose="assistants")
        logger.info(f"Uploaded file {path}, ID: {file_obj.id}")
        return file_obj

    async def update_assistant_files(self, file_ids: list[str], tools: list[dict[str, Any]] | None = None) -> Any:
        """
        Updates the local configuration. 
        These files/tools will be injected into the NEXT 'submit_message' call.
        """
        self.attached_file_ids = file_ids
        if tools is not None:
            self.tools_config = tools
            
        logger.info(f"Updated config: {len(file_ids)} files, {len(self.tools_config)} tools.")
        
        return self.assistant

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_conversation_to_file(self, thread_id: Optional[str] = None, out_dir: Optional[str] = None) -> None:
        """Dumps the in-memory history to JSON."""
        thread_id = thread_id or self.thread_id
        if not thread_id or thread_id not in self.history:
            return
        out_dir = out_dir or os.path.join(os.path.dirname(__file__), "conversations", "assistant")
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fname = f"conversation_openai_{thread_id}_{ts}.json"
        
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as fh:
            json.dump(self.history[thread_id], fh, ensure_ascii=False, indent=2)

    async def close(self):
        """Closes the underlying HTTP client to release network resources."""
        if self.client:
            await self.client.close()
            logger.debug("OpenAI HTTP client closed.")
            