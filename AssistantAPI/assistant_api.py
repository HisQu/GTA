# assistant_api.py
import os
import sys
FILE_PATH = os.path.abspath(__file__)
FILE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(FILE_DIR)

sys.path.append(ROOT_DIR)

import asyncio
import logging
from datetime import datetime
from typing import Any, Optional, List

from model_definitions import (
    resolve_model_api,
    OPENAI_API_KEY_ENV,
    GOOGLE_API_KEY_ENV,
)
from assistant_abc import AssistantImplementation
from AssistantAPI.openai_assistant_impl import OpenAIAssistantImplementation
from AssistantAPI.gemini_assistant_impl import GeminiAssistantImplementation

# Logging Setup
LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, datetime.now().strftime("assistant_api_%Y%m%dT%H%M%S.log")),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class AssistantAPIClient:
    """
    A unified facade for interacting with different AI assistant APIs, such as
    OpenAI Assistants and Google Gemini. It provides a consistent interface for
    creating assistants, managing conversation threads, and running interactions.
    """

    def __init__(self, model_name_for_creation: str, assistant_id: Optional[str] = None):
        """
        Initializes the AssistantAPIClient.

        Args:
            model_name_for_creation (str): The model name (e.g., "gpt-4o", "gemini-1.5-pro")
                                           to determine the backend API and model to use.
            assistant_id (Optional[str]): An existing assistant ID to load. If provided,
                                          the client will attempt to retrieve this assistant
                                          instead of creating a new one.
        """
        self.initial_model_name = model_name_for_creation
        self.resolved_model_name, self.api_type = resolve_model_api(model_name_for_creation)
        logger.info(f"AssistantAPIClient initialising for {self.api_type} with model '{self.resolved_model_name}' (user specified: '{model_name_for_creation}')")

        self.impl: AssistantImplementation

        if self.api_type == "openai":
            api_key = os.getenv(OPENAI_API_KEY_ENV)
            if not api_key:
                raise EnvironmentError(f"Environment variable {OPENAI_API_KEY_ENV} not set for OpenAI.")
            self.impl = OpenAIAssistantImplementation(api_key=api_key, assistant_id=assistant_id)
        elif self.api_type == "google":
            api_key = os.getenv(GOOGLE_API_KEY_ENV)
            if not api_key:
                raise EnvironmentError(f"Environment variable {GOOGLE_API_KEY_ENV} not set for Google Gemini.")
            
            pro_model_name, flash_model_name = None, None
            if "pro" in self.resolved_model_name.lower():
                pro_model_name = self.resolved_model_name
                try:
                    flash_short_name = model_name_for_creation.lower().replace("pro", "flash")
                    flash_model_name, _ = resolve_model_api(flash_short_name)
                except ValueError:
                    logger.warning(f"Could not auto-determine Flash model for Pro '{model_name_for_creation}'.")
            elif "flash" in self.resolved_model_name.lower():
                flash_model_name = self.resolved_model_name

            self.impl = GeminiAssistantImplementation(
                api_key=api_key, model_name=self.resolved_model_name, assistant_id=assistant_id,
                pro_model_name=pro_model_name, flash_model_name=flash_model_name
            )
        else:
            raise ValueError(f"Unsupported API type '{self.api_type}' for model '{self.resolved_model_name}'.")

        self.assistant_obj: Optional[Any] = None
        self.last_run_obj: Optional[Any] = None
        
        logger.debug(f"Client implementation type: {type(self.impl).__name__}")

    @property
    def assistant_id(self) -> Optional[str]:
        return self.impl.assistant_id

    @property
    def thread_id(self) -> Optional[str]:
        return self.impl.thread_id

    async def init_assistant(self, name: Optional[str] = None, instructions: Optional[str] = None, model_override: Optional[str] = None) -> None:
        """
        Initializes or creates an assistant and ensures a thread is ready.

        If an `assistant_id` was provided during construction, this method loads it.
        Otherwise, it creates a new assistant using the provided name and instructions.
        It ensures a conversation thread is active before returning.

        Args:
            name (Optional[str]): The name for a new assistant. Required if creating.
            instructions (Optional[str]): The system prompt for a new assistant. Required if creating.
            model_override (Optional[str]): A model name to use for creation, overriding the default.
        
        Raises:
            ValueError: If the assistant cannot be initialized due to missing information.
        """
        effective_model = self.resolved_model_name
        if model_override:
            resolved_override_model, api_type_override = resolve_model_api(model_override)
            if api_type_override != self.api_type:
                raise ValueError(f"Model override '{model_override}' belongs to a different API type.")
            effective_model = resolved_override_model
            logger.info(f"Overriding model for init/creation to: {effective_model}")

        if self.impl.assistant_id and not (name and instructions):
            logger.info(f"Attempting to load existing assistant '{self.impl.assistant_id}'")
            await self.impl.initialize()
            self.assistant_obj = getattr(self.impl, 'assistant', None)

            if self.assistant_obj:
                if hasattr(self.assistant_obj, 'model'):
                    self.resolved_model_name = self.assistant_obj.model
            else:
                if not getattr(self.impl, 'system_instruction', None):
                    logger.warning(f"Failed to load assistant '{self.impl.assistant_id}'. Clearing ID to allow creation.")
                    self.impl.assistant_id = None

        if not self.impl.assistant_id and name and instructions:
            logger.info(f"Creating new assistant. Name='{name}', Model='{effective_model}'")
            assistant_data, thread_data = await self.impl.create_assistant(name, instructions, effective_model)
            
            self.assistant_obj = assistant_data
            self.impl.assistant_id = getattr(assistant_data, 'id', assistant_data.get('id'))
            self.impl.thread_id = getattr(thread_data, 'id', thread_data)
            self.resolved_model_name = effective_model
            logger.info(f"Created assistant '{self.assistant_id}' with thread '{self.thread_id}'.")
        
        elif not self.assistant_id:
            raise ValueError("Assistant could not be initialized: No ID to load, and name/instructions missing for creation.")
            
        if not self.thread_id:
            logger.info("No active thread found, creating a new one.")
            await self.start_new_thread()

        logger.info(f"Client ready. Assistant ID: '{self.assistant_id}', Thread ID: '{self.thread_id}'.")

    async def update_system_prompt(self, new_prompt: str) -> None:
        """
        Updates the system prompt (instructions) for the current assistant.

        Args:
            new_prompt (str): The new set of instructions for the assistant.
        
        Raises:
            RuntimeError: If the assistant has not been initialized.
        """
        if not self.assistant_id:
            raise RuntimeError("Assistant not initialized. Cannot update system prompt.")
        logger.info(f"Updating system prompt for assistant '{self.assistant_id}' to: '{new_prompt[:100]}...'")
        self.assistant_obj = await self.impl.update_assistant_prompt(new_prompt)
        logger.info("System prompt updated successfully.")

    async def start_new_thread(self) -> str:
        """
        Creates a new, empty conversation thread, making it the active thread.

        Returns:
            str: The ID of the newly created thread.
        
        Raises:
            RuntimeError: If the assistant has not been initialized.
        """
        if not self.assistant_id:
            raise RuntimeError("Assistant not initialized. Cannot create a new thread.")
        logger.info("Starting a new thread...")
        thread_obj = await self.impl.create_thread()
        thread_id = getattr(thread_obj, 'id', thread_obj)
        self.impl.thread_id = thread_id
        self.last_run_obj = None
        logger.info(f"Started new thread: '{thread_id}'")
        return thread_id

    async def start_run(self, user_message: str, previous_conversation: Optional[List[dict[str, str]]] = None) -> Optional[str]:
        """
        Sends a message to the active thread and starts a run to get a response.

        Args:
            user_message (str): The user's message to the assistant.
            previous_conversation (Optional): This argument is not currently supported.

        Returns:
            Optional[str]: The ID of the run that was initiated.
        
        Raises:
            RuntimeError: If there is no active thread.
        """
        if not self.thread_id:
            raise RuntimeError("No active thread. Call start_new_thread() or init_assistant() first.")
        if previous_conversation:
             logger.warning("'previous_conversation' argument is not fully supported in this facade version.")

        logger.info(f"Starting run in thread '{self.thread_id}' with message: '{user_message[:50]}...'")
        self.last_run_obj = await self.impl.submit_message_to_assistant(user_message, self.thread_id)
        
        if self.last_run_obj:
            run_id = getattr(self.last_run_obj, 'id', self.last_run_obj.get('id'))
            status = getattr(self.last_run_obj, 'status', self.last_run_obj.get('status'))
        logger.info(f"{self.api_type.capitalize()} Run '{run_id}' started with status '{status}'.")
        return run_id

    async def wait_for_run_completion(self) -> Any:
        """
        Waits for the most recently started run to complete.

        Returns:
            Any: The completed run object from the backend API.
        
        Raises:
            ValueError: If no run has been started yet.
        """
        if not self.last_run_obj or not self.thread_id:
            raise ValueError("No run has been started or thread is not active.")
        
        run_id = getattr(self.last_run_obj, 'id', self.last_run_obj.get('id'))
        logger.info(f"Waiting for run '{run_id}' in thread '{self.thread_id}' to complete...")
        
        self.last_run_obj = await self.impl.wait_on_run(self.last_run_obj, self.thread_id)
        
        if self.last_run_obj:
            status = getattr(self.last_run_obj, 'status', self.last_run_obj.get('status'))
            logger.info(f"Run '{run_id}' finished with status: '{status}'.")
        return self.last_run_obj

    async def get_latest_response(self) -> Optional[str]:
        """
        Retrieves the most recent message from the assistant in the active thread.

        Returns:
            Optional[str]: The text of the assistant's last message, or None if not found.

        Raises:
            RuntimeError: If there is no active thread.
        """
        if not self.thread_id:
            raise RuntimeError("No active thread to get a response from.")
        
        logger.debug(f"Fetching latest response from thread '{self.thread_id}'.")
        all_messages = await self.impl.get_response_messages(self.thread_id)
        
        latest_content_tuple = self.impl.get_latest_message_content(all_messages)
        
        if latest_content_tuple:
            response_text, _ = latest_content_tuple
            logger.info(f"Latest assistant response in thread '{self.thread_id}': '{response_text[:100]}...'")
            return response_text
            
        logger.info(f"No assistant response found in thread '{self.thread_id}'.")
        return None

    async def restart_thread(self, delete_old_openai_thread: bool = False) -> str:
        """
        Ends the current conversation and starts a new one.

        This creates a new thread and, optionally, deletes the old one on the server.
        For Gemini, the "thread" is local and always cleaned up. For OpenAI, server-side
        deletion is controlled by the `delete_old_openai_thread` flag.

        Args:
            delete_old_openai_thread (bool): If True and using OpenAI, the old thread
                                             will be deleted from OpenAI's servers.

        Returns:
            str: The ID of the new, active thread.
        """
        old_thread_id = self.thread_id
        logger.info(f"Restarting thread. Current thread ID: '{old_thread_id}'.")

        new_thread_id = await self.start_new_thread()
        logger.info(f"Successfully started new thread: '{new_thread_id}'.")

        if old_thread_id:
            if self.api_type == "openai" and not delete_old_openai_thread:
                 logger.info(f"OpenAI thread '{old_thread_id}' is orphaned and not deleted from the server.")
            else:
                 logger.info(f"Attempting to delete old thread '{old_thread_id}'.")
                 await self.impl.delete_thread(old_thread_id)
        
        return new_thread_id

    async def cleanup_client(self, keep_conversations: bool = False) -> bool:
        """
        Deletes the assistant from the backend and clears all local state.

        This is a destructive operation that resets the client.

        Args:
            keep_conversations (bool): If False, conversation log files will be deleted
                                       (Note: this feature is not yet implemented).

        Returns:
            bool: True if the assistant was deleted successfully or if there was nothing to delete.
        """
        logger.info(f"Initiating cleanup for assistant '{self.assistant_id}'.")
        deleted_successfully = False
        if self.assistant_id:
            deleted_successfully = await self.impl.delete_assistant()
            if deleted_successfully:
                logger.info(f"Assistant '{self.assistant_id}' was processed for deletion/reset.")
            else:
                logger.warning(f"Implementation reported failure deleting/resetting assistant '{self.assistant_id}'.")
        else:
            logger.info("No assistant ID set; no server-side deletion attempted.")
            deleted_successfully = True

        self.impl.assistant_id = None
        self.impl.thread_id = None
        self.assistant_obj = None
        self.last_run_obj = None
        
        if not keep_conversations:
            logger.info("Cleanup: 'keep_conversations=False' - physical log deletion not yet implemented.")
        
        logger.info("Client cleanup process finished.")
        return deleted_successfully

    def save_conversation_log(self, output_dir: Optional[str] = None) -> None:
        """
        Saves the full conversation history of the active thread to a JSON file.

        Args:
            output_dir (Optional[str]): The directory to save the file in. Defaults to
                                        '../conversations/assistant_[api_type]'.
        """
        if not self.thread_id:
            logger.warning("No active thread to save conversation from.")
            return

        api_type_str = "openai" if self.api_type == "openai" else "gemini"
        if output_dir is None:
            base_conv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "conversations")
            output_dir = os.path.join(base_conv_path, f"assistant_{api_type_str}")
        
        try:
            self.impl.save_conversation_to_file(self.thread_id, output_dir=output_dir)
        except Exception as e:
            logger.error(f"Error during save_conversation_log for thread '{self.thread_id}': {e}")


# Demo and Main execution block remains the same.
async def _demo():
    print("AssistantAPIClient Demo")
    try:
        # Test with OpenAI
        print("\n--- OpenAI Demo ---")
        if not os.getenv(OPENAI_API_KEY_ENV):
            print(f"{OPENAI_API_KEY_ENV} not set. Skipping OpenAI demo.")
        else:
            openai_client = AssistantAPIClient(model_name_for_creation="gpt-4o")
            await openai_client.init_assistant(name="OpenAI Demo Assistant", instructions="You are a witty and concise assistant.")
            
            await openai_client.start_run(user_message="Hello, OpenAI! Tell me a fun fact about programming.")
            await openai_client.wait_for_run_completion()
            response = await openai_client.get_latest_response()
            print(f"OpenAI Response: {response}")
            openai_client.save_conversation_log()
            await openai_client.cleanup_client()

        # Test with Gemini
        print("\n--- Gemini Demo ---")
        if not os.getenv(GOOGLE_API_KEY_ENV):
            print(f"{GOOGLE_API_KEY_ENV} not set. Skipping Gemini demo.")
        else:
            gemini_client = AssistantAPIClient(model_name_for_creation="gemini-1.5-pro")
            await gemini_client.init_assistant(name="Gemini Demo Assistant", instructions="You are a poetic and brief assistant.")
            
            await gemini_client.start_run(user_message="Hello, Gemini! Write a short poem about code.")
            await openai_client.wait_for_run_completion()
            response_gemini = await gemini_client.get_latest_response()
            print(f"Gemini Response: {response_gemini}")
            gemini_client.save_conversation_log()
            await gemini_client.cleanup_client()

    except Exception as e:
        print(f"An error occurred during the demo: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # We need to load environment variables, e.g., from a .env file
    # from dotenv import load_dotenv
    # load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    asyncio.run(_demo())