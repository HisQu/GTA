import os
import sys

FILE_PATH = os.path.abspath(__file__)
FILE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(FILE_DIR)

sys.path.append(ROOT_DIR)

import asyncio
import logging

from typing import Any, Optional, Union, cast

from gta.model_definitions import (
    resolve_model_api,
    OPENAI_API_KEY_ENV,
    GOOGLE_API_KEY_ENV,
    get_kisski_api_key,
    get_kisski_base_url,
)
from gta.capabilities import (
    ModelCapabilities,
    get_model_capabilities as _get_model_capabilities,
    list_registered_model_capabilities as _list_registered_model_capabilities,
    list_available_models as _list_available_models,
)

from gta.AssistantAPI.run_result import RunResult
from gta.AssistantAPI.openai_assistant_impl import OpenAIAssistantImplementation
from gta.AssistantAPI.gemini_assistant_impl import GeminiAssistantImplementation
from gta.AssistantAPI.kisski_assistant_impl import KisskiAssistantImplementation

# ---------------------------------------------------------------------------
# Logging -------------------------------------------------------------------
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public facade --------------------------------------------------------------
# ---------------------------------------------------------------------------
AssistantObject = Any  # from openai.types.beta.assistant import Assistant
GeminiAssistantConfig = dict[str, Any]


class AssistantAPIClient:
    """Unified wrapper around OpenAI Assistants and Google Gemini."""

    # ---------------------------------------------------------------------
    # Construction ---------------------------------------------------------
    # ---------------------------------------------------------------------

    def __init__(
        self,
        model_name_for_creation: str,
        assistant_id: Optional[str] = None,
        *,
        max_retries: int = 3,
        retry_max_wait: float = 60.0,
    ):
        """
        Parameters
        ----------
        max_retries:
            Maximum total number of attempts (initial attempt + retries) for
            transient API errors (503, 429, connection errors).
            E.g. ``3`` means 1 initial call and up to 2 automatic retries.
        retry_max_wait:
            Maximum seconds to wait between consecutive retry attempts.
        """
        self.initial_model_name = model_name_for_creation
        self.resolved_model_name, self.api_type = resolve_model_api(
            model_name_for_creation
        )
        logger.info(
            f"AssistantAPIClient initialising for {self.api_type} with model '{self.resolved_model_name}' (user specified: '{model_name_for_creation}')"
        )

        self.assistant_id: Optional[str] = assistant_id
        self.assistant_obj: Optional[Union[AssistantObject, GeminiAssistantConfig]] = (
            None
        )
        self.thread_id: Optional[str] = None
        self.last_run_obj: Optional[RunResult] = None

        # Implementation specific details
        self.impl: Union[
            OpenAIAssistantImplementation,
            GeminiAssistantImplementation,
            KisskiAssistantImplementation,
        ]

        if self.api_type == "openai":
            api_key = os.getenv(OPENAI_API_KEY_ENV)
            if not api_key:
                raise EnvironmentError(
                    f"Environment variable {OPENAI_API_KEY_ENV} not set for OpenAI."
                )
            self.impl = OpenAIAssistantImplementation(
                api_key=api_key,
                assistant_id=self.assistant_id,
                max_retries=max_retries,
                retry_max_wait=retry_max_wait,
            )
        elif self.api_type == "google":
            api_key = os.getenv(GOOGLE_API_KEY_ENV)
            if not api_key:
                raise EnvironmentError(
                    f"Environment variable {GOOGLE_API_KEY_ENV} not set for Google Gemini."
                )

            pro_model_name, flash_model_name = None, None
            # Determine Pro/Flash variants for fallback
            if "pro" in self.resolved_model_name.lower():
                pro_model_name = self.resolved_model_name
                try:  # Heuristic to find corresponding flash model
                    # Always target provider-rolling latest Flash for Pro fallback.
                    # This keeps fallback aligned to the newest Flash generation.
                    flash_model_name, _ = resolve_model_api("gemini-flash")
                except ValueError:
                    logger.warning(
                        "Could not resolve rolling Flash fallback for Pro '%s'. "
                        "Falling back to same-family name conversion.",
                        model_name_for_creation,
                    )
                    try:
                        flash_short_name = model_name_for_creation.lower().replace(
                            "pro", "flash"
                        )
                        flash_model_name, _ = resolve_model_api(flash_short_name)
                    except ValueError:
                        logger.warning(
                            "Could not auto-determine same-family Flash model for Pro '%s'. "
                            "Fallback might be limited.",
                            model_name_for_creation,
                        )
            elif "flash" in self.resolved_model_name.lower():
                flash_model_name = self.resolved_model_name
                # Could try to find a pro, but primary fallback is Pro -> Flash

            self.impl = GeminiAssistantImplementation(
                api_key=api_key,
                model_name=self.resolved_model_name,
                assistant_id=self.assistant_id,
                pro_model_name=pro_model_name,
                flash_model_name=flash_model_name,
                max_retries=max_retries,
                retry_max_wait=retry_max_wait,
            )
        elif self.api_type == "kisski":
            api_key = get_kisski_api_key()
            if not api_key:
                raise EnvironmentError(
                    "Environment variable KISSKI_API_KEY not set for KISSKI."
                )
            self.impl = KisskiAssistantImplementation(
                api_key=api_key,
                model_name=self.resolved_model_name,
                assistant_id=self.assistant_id,
                base_url=get_kisski_base_url(),
                max_retries=max_retries,
                retry_max_wait=retry_max_wait,
            )
        else:
            raise ValueError(
                f"Unsupported API type '{self.api_type}' for model '{self.resolved_model_name}'."
            )
        logger.debug(f"Client implementation type: {type(self.impl).__name__}")

    # ------------------------------------------------------------------
    # High-level operations --------------------------------------------
    # ------------------------------------------------------------------
    async def init_assistant(
        self,
        name: Optional[str] = None,
        instructions: Optional[str] = None,
        model_override: Optional[str] = None,
    ) -> None:
        """
        Initializes the assistant.
        - If self.assistant_id is set (from constructor), attempts to load the existing assistant.
        - Otherwise, if name & instructions are provided, creates a new assistant.
        - A model for creation can be specified or defaults to the client's initial model.
        - Ensures a thread is ready for interaction.
        """
        if self.api_type not in ["openai", "google", "kisski"]:
            raise ValueError(
                f"Unsupported API type '{self.api_type}' for assistant initialization."
            )
        effective_model = self.resolved_model_name
        if model_override:
            resolved_override_model, api_type_override = resolve_model_api(
                model_override
            )
            if api_type_override != self.api_type:
                raise ValueError(
                    f"Model override '{model_override}' belongs to a different API type ({api_type_override}) than client ({self.api_type})."
                )
            effective_model = resolved_override_model
            logger.info(f"Overriding model for init/creation to: {effective_model}")

        if self.assistant_id and not (
            name and instructions
        ):  # Prioritize loading if ID exists and not explicitly creating new
            logger.info(f"Attempting to load existing assistant '{self.assistant_id}'")
            await (
                self.impl.initialize()
            )  # Implementation handles loading its own assistant object
            if self.api_type == "openai":
                self.assistant_obj = self.impl.assistant  # type: ignore
                if not self.assistant_obj:
                    logger.warning(
                        f"Failed to load OpenAI assistant '{self.assistant_id}'. Clearing ID to allow creation."
                    )
                    self.assistant_id = None  # Allow creation if loading failed
                else:
                    self.resolved_model_name = (
                        self.assistant_obj.model
                    )  # Update model from loaded assistant
            elif self.api_type in {"google", "kisski"}:
                # Gemini/KISSKI implementations keep assistant state locally.
                # If system_instruction is set in impl, it means it was "configured".
                if self.impl.system_instruction and self.impl.current_model_name:  # type: ignore
                    self.assistant_obj = {
                        "id": self.impl.local_assistant_id,
                        "name": "Loaded Local Config",
                        "instructions": self.impl.system_instruction,
                        "model": self.impl.current_model_name,
                        "object": f"{self.api_type}_assistant_config",
                    }  # type: ignore
                    self.resolved_model_name = self.impl.current_model_name  # type: ignore
                elif (
                    name and instructions
                ):  # ID was given, but no config found, so create with given params
                    logger.info(
                        f"{self.api_type} assistant_id '{self.assistant_id}' provided, but no existing config found. Will create with new params."
                    )
                else:  # ID provided, but no config and no new params to create
                    logger.warning(
                        f"{self.api_type} assistant_id '{self.assistant_id}' provided, but no configuration loaded or provided. Clearing ID to allow creation."
                    )
                    self.assistant_id = None

        if not self.assistant_id and name and instructions:
            logger.info(
                f"Creating new assistant. Name='{name}', Model='{effective_model}'"
            )
            assistant_data, thread_data = await self.impl.create_assistant(
                name, instructions, effective_model
            )
            self.assistant_obj = assistant_data
            if (
                self.api_type == "openai"
            ):  # OpenAI impl create_assistant returns Assistant object and Thread object
                self.assistant_id = assistant_data.id  # type: ignore
                self.thread_id = thread_data.id  # type: ignore
            elif self.api_type in {
                "google",
                "kisski",
            }:  # local impls return config_dict and thread_id string
                self.assistant_id = assistant_data["id"]  # type: ignore
                self.thread_id = thread_data  # type: ignore
            self.resolved_model_name = effective_model  # Model used for creation
            logger.info(
                f"Created assistant '{self.assistant_id}' with thread '{self.thread_id}' using model '{self.resolved_model_name}'."
            )

        elif (
            not self.assistant_obj and not self.assistant_id
        ):  # If neither loaded nor created
            raise ValueError(
                "Assistant could not be initialized: No ID to load, and name/instructions missing for creation."
            )

        # Ensure a thread is active if one wasn't created/assigned during assistant creation/loading
        if not self.thread_id:
            if self.impl.thread_id:  # check if impl has one from previous ops
                self.thread_id = self.impl.thread_id
            else:
                logger.info("No active thread found, creating a new one.")
                await self.start_new_thread()  # This sets self.thread_id

        logger.info(
            f"Client ready. Assistant ID: '{self.assistant_id}', Thread ID: '{self.thread_id}', Model: '{self.resolved_model_name}'."
        )

    async def update_system_prompt(self, new_prompt: str) -> None:
        if not self.assistant_id or not self.assistant_obj:
            raise RuntimeError(
                "Assistant not initialized. Cannot update system prompt."
            )
        logger.info(
            f"Updating system prompt for assistant '{self.assistant_id}' to: '{new_prompt[:100]}...'"
        )
        if self.api_type == "openai":
            self.assistant_obj = await self.impl.update_assistant_prompt(new_prompt)  # type: ignore
        else:  # Gemini/KISSKI
            self.assistant_obj = await self.impl.update_assistant_prompt(
                self.assistant_id, new_prompt
            )  # type: ignore
        logger.info("System prompt updated successfully.")

    async def start_new_thread(self) -> str:
        if (
            not self.assistant_id
        ):  # An assistant (even conceptual for Gemini) must exist
            raise RuntimeError(
                "Assistant not initialized. Cannot create a new thread without an assistant context."
            )
        logger.info("Starting a new thread...")
        thread_obj_or_id = await self.impl.create_thread()
        if self.api_type == "openai":
            self.thread_id = thread_obj_or_id.id  # type: ignore
            self.impl.thread_id = (
                self.thread_id
            )  # Keep impl in sync if it uses self.thread_id
        else:  # Gemini/KISSKI
            self.thread_id = thread_obj_or_id  # type: ignore
            self.impl.thread_id = self.thread_id  # Keep impl in sync

        self.last_run_obj = None  # Reset last run for the new thread
        logger.info(f"Started new thread: '{self.thread_id}'")
        return self.thread_id  # type: ignore

    async def start_run(
        self,
        user_message: str,
        previous_conversation: Optional[list[dict[str, str]]] = None,
        *,
        max_tokens: int | None = None,
        generation_budget: dict[str, Any] | None = None,
    ) -> str:
        """Start one assistant request.

        :param user_message: New user message.
        :param previous_conversation: Optional history hydration request.
        :param max_tokens: KISSKI-only request-local completion cap.
        :param generation_budget: KISSKI-only predictive budget audit record.
        :return: Provider run identifier.
        """
        if not self.thread_id:
            raise RuntimeError(
                "No active thread. Call start_new_thread() or init_assistant() first."
            )
        if previous_conversation:
            # This is complex. For OpenAI, messages are added to the thread.
            # For Gemini, history is part of ChatSession. This facade doesn't directly manage Gemini history injection mid-stream.
            logger.warning(
                "'previous_conversation' argument in start_run is not fully supported for hydrating arbitrary history in this facade version."
            )

        logger.info(
            f"Starting run in thread '{self.thread_id}' with message: '{user_message[:50]}...'"
        )
        if self.api_type == "kisski":
            kisski_impl = cast(KisskiAssistantImplementation, self.impl)
            self.last_run_obj = await kisski_impl.submit_message_to_assistant(
                user_message,
                self.thread_id,
                max_tokens=max_tokens,
                generation_budget=generation_budget,
            )
        else:
            if max_tokens is not None or generation_budget is not None:
                raise ValueError(
                    "Request-local generation budgets are supported only "
                    "by the KISSKI assistant adapter."
                )
            self.last_run_obj = await self.impl.submit_message_to_assistant(
                user_message,
                self.thread_id,
            )

        logger.info(
            f"Run '{self.last_run_obj.id}' started with status '{self.last_run_obj.status}'."
        )
        return self.last_run_obj.id

    async def wait_for_run_completion(self) -> RunResult:
        if not self.last_run_obj:
            raise ValueError("No run has been started to wait for.")

        run_identifier = self.last_run_obj.id
        logger.info(
            f"Waiting for run '{run_identifier}' in thread '{self.thread_id}' to complete..."
        )

        # Pass the specific run object and thread_id to the implementation's wait method
        self.last_run_obj = await self.impl.wait_on_run(
            self.last_run_obj, self.thread_id
        )

        logger.info(
            f"Run '{run_identifier}' finished with status: '{self.last_run_obj.status}'."
        )
        return self.last_run_obj

    async def get_latest_response(self) -> Optional[str]:
        if not self.thread_id:
            raise RuntimeError("No active thread to get a response from.")

        logger.debug(f"Fetching latest response from thread '{self.thread_id}'.")
        all_messages = await self.impl.get_response_messages(self.thread_id)

        latest_content_tuple = self.impl.get_latest_message_content(all_messages)  # type: ignore # (text, annotations) or None

        if latest_content_tuple:
            response_text = latest_content_tuple[0]
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"Latest assistant response in thread '{self.thread_id}': '{response_text}...'"
                )
            else:
                logger.info(
                    f"Latest assistant response in thread '{self.thread_id}': '{response_text[:100]}...'"
                )
            return response_text
        logger.info(f"No assistant response found in thread '{self.thread_id}'.")
        return None

    async def restart_thread(self, delete_old_openai_thread: bool = False) -> str:
        """
        Restarts the conversation by creating a new thread and cleaning up the old one.
        For OpenAI, the old thread is orphaned on the server unless `delete_old_openai_thread` is True.
        For Gemini, the old in-memory thread data is discarded.
        Returns:
            The ID of the new thread.
        """
        old_thread_id = self.thread_id
        logger.info(f"Restarting thread. Current thread ID: '{old_thread_id}'.")

        # 1. Create the new thread first to ensure we have a valid new session.
        new_thread_id = await self.start_new_thread()
        logger.info(f"Successfully started new thread: '{new_thread_id}'.")

        # 2. Now, clean up the old thread.
        if old_thread_id:
            if self.api_type == "openai":
                if delete_old_openai_thread:
                    logger.info(
                        f"Attempting to delete old OpenAI thread '{old_thread_id}' from the server."
                    )
                    await self.impl.delete_thread(old_thread_id)
                else:
                    logger.info(
                        f"OpenAI thread '{old_thread_id}' is now orphaned. It has not been deleted from the server."
                    )

            elif self.api_type in {"google", "kisski"}:
                # For local implementations, the "thread" is in-memory.
                await self.impl.delete_thread(old_thread_id)

        return new_thread_id

    async def cleanup_client(self, keep_conversations: bool = False) -> bool:
        logger.info(f"Initiating cleanup for assistant '{self.assistant_id}'.")

        # 1. Reset/Delete the assistant state
        deleted_successfully = False
        if self.assistant_id:
            if self.api_type == "openai":
                self.impl.assistant_id = self.assistant_id

            deleted_successfully = await self.impl.delete_assistant()
            if deleted_successfully:
                logger.info(f"Assistant '{self.assistant_id}' reset successfully.")
            else:
                logger.warning(f"Failed to reset assistant '{self.assistant_id}'.")
        else:
            deleted_successfully = True

        # 2. Close the HTTP connection (Fixes ResourceWarnings)
        if hasattr(self.impl, "close"):
            await self.impl.close()

        # 3. Clear local state
        self.assistant_id = None
        self.assistant_obj = None
        self.thread_id = None
        self.last_run_obj = None

        if not keep_conversations:
            logger.info(
                "Cleanup: 'keep_conversations=False' - physical log deletion not yet implemented."
            )

        logger.info("Client cleanup process finished.")
        return deleted_successfully

    def save_conversation_log(self, output_dir: Optional[str] = None) -> None:
        if not self.thread_id:
            logger.warning("No active thread to save conversation from.")
            return

        # Determine default directory based on API type
        api_type_str = {"openai": "openai", "google": "gemini", "kisski": "kisski"}[
            self.api_type
        ]
        if output_dir is None:
            # Ensure consistent path construction relative to assistant_api.py's location
            base_conv_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "..", "conversations"
            )  # Up one then into conversations
            output_dir = os.path.join(base_conv_path, f"assistant_{api_type_str}")

        try:
            os.makedirs(output_dir, exist_ok=True)
            self.impl.save_conversation_to_file(self.thread_id, output_dir=output_dir)
            logger.info(
                f"Conversation for thread '{self.thread_id}' attempted to be saved by implementation in '{output_dir}'."
            )
        except Exception as e:
            logger.error(
                f"Error during save_conversation_log for thread '{self.thread_id}': {e}"
            )

    async def get_model_capabilities(
        self,
        model_name: Optional[str] = None,
        *,
        prefer_live: bool = True,
    ) -> ModelCapabilities:
        target = model_name or self.initial_model_name
        return await _get_model_capabilities(target, prefer_live=prefer_live)

    async def list_registered_model_capabilities(
        self,
        *,
        prefer_live: bool = True,
    ) -> list[ModelCapabilities]:
        return await _list_registered_model_capabilities(prefer_live=prefer_live)

    async def list_available_models(
        self, provider: Optional[str] = None
    ) -> dict[str, list[str]]:
        if provider not in (None, "openai", "google", "kisski"):
            raise ValueError(
                "provider must be one of: None, 'openai', 'google', 'kisski'"
            )
        return await _list_available_models(provider=provider)


# ---------------------------------------------------------------------------
# Minimal CLI test -----------------------------------------------------------
# ---------------------------------------------------------------------------
async def _demo():
    print("AssistantAPIClient Demo")
    try:
        # Test with OpenAI
        print("\n--- OpenAI Demo ---")
        # Ensure OPENAI_API_KEY is set in your environment
        if not os.getenv(OPENAI_API_KEY_ENV):
            print(f"{OPENAI_API_KEY_ENV} not set. Skipping OpenAI demo.")
        else:
            openai_client = AssistantAPIClient(model_name_for_creation="gpt-4o")
            await openai_client.init_assistant(
                name="OpenAI Demo Assistant",
                instructions="You are a witty and concise assistant.",
            )

            await openai_client.start_run(
                user_message="Hello, OpenAI! Tell me a fun fact about programming."
            )
            await openai_client.wait_for_run_completion()
            response = await openai_client.get_latest_response()
            print(f"OpenAI Response: {response}")
            openai_client.save_conversation_log()
            await openai_client.cleanup_client()

        # Test with Gemini
        print("\n--- Gemini Demo ---")
        # Ensure GOOGLE_API_KEY is set
        if not os.getenv(GOOGLE_API_KEY_ENV):
            print(f"{GOOGLE_API_KEY_ENV} not set. Skipping Gemini demo.")
        else:
            # Use "gemini-2.5-pro" to test fallback, or "gemini-2.5-flash" for direct flash
            gemini_client = AssistantAPIClient(
                model_name_for_creation="gemini-2.5-pro"
            )  # Test Pro, expects fallback
            await gemini_client.init_assistant(
                name="Gemini Demo Assistant",
                instructions="You are a poetic and brief assistant.",
            )

            await gemini_client.start_run(
                user_message="Hello, Gemini! Write a short poem about code."
            )
            await (
                gemini_client.wait_for_run_completion()
            )  # Gemini is sync, but good for consistency
            response_gemini = await gemini_client.get_latest_response()
            print(f"Gemini Response: {response_gemini}")
            gemini_client.save_conversation_log()
            await gemini_client.cleanup_client()

    except Exception as e:
        print(f"An error occurred during the demo: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    # Setup basic logging for demo
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    asyncio.run(_demo())
