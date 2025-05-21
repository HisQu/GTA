# your_submodule/test_gta_clients.py
import unittest
import os
import uuid
from typing import Optional

# Ensure the submodule root is in sys.path for imports if running script directly
import sys
current_script_dir = os.path.dirname(os.path.abspath(__file__))
if current_script_dir not in sys.path:
    sys.path.insert(0, current_script_dir)

from ChatAPI.chat_api import ChatAPIClient
from AssistantAPI.assistant_api import AssistantAPIClient

# --- Configuration for Tests ---
# Ensure these .env files exist in the specified locations with valid API keys
# ChatAPI/.env and AssistantAPI/.env

# Models for testing (using short names, client will resolve)
OPENAI_CHAT_MODELS_TO_TEST = ["gpt-4o", "o3-mini"]
GEMINI_CHAT_MODELS_TO_TEST = ["gemeni-2.5-flash", "gemeni-2.5-pro"]

# For Assistants, typically more capable models are used.
# We'll use one primary model for OpenAI Assistant creation for conciseness,
# and one for Gemini "Assistant" configuration.
OPENAI_ASSISTANT_MODEL = "gpt-4o" # Model for creating OpenAI Assistants
GEMINI_ASSISTANT_MODEL = "gemeni-2.5-pro" # Model for configuring Gemini "Assistants"

# --- Helper Functions ---
def create_env_file_if_not_exists(path: str, content: str):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(content)
        print(f"Created dummy .env file at {path} for testing. Ensure it has REAL keys for tests to pass.")

# Example: Prepare dummy .env files if you want to ensure they exist.
# However, tests will fail if keys are not real.
# It's better to assume the user has set these up as per main script instructions.
# CHAT_API_ENV_PATH = os.path.join(current_script_dir, "ChatAPI", ".env")
# ASSISTANT_API_ENV_PATH = os.path.join(current_script_dir, "AssistantAPI", ".env")
# DEFAULT_ENV_CONTENT = "OPENAI_API_KEY=YOUR_OPENAI_KEY_HERE\nGOOGLE_API_KEY=YOUR_GOOGLE_KEY_HERE\n"
# create_env_file_if_not_exists(CHAT_API_ENV_PATH, DEFAULT_ENV_CONTENT)
# create_env_file_if_not_exists(ASSISTANT_API_ENV_PATH, DEFAULT_ENV_CONTENT)


class TestChatAPIClient(unittest.IsolatedAsyncioTestCase):

    async def _test_send_message(self, client: ChatAPIClient, expected_response_keyword: str):
        prompt = "What is the capital of France? Respond with only the name of the city."
        response = await client.send_message(prompt)
        self.assertIn(expected_response_keyword.lower(), response.lower(),
                      f"Response '{response}' did not contain '{expected_response_keyword}' for model {client.resolved_model_name}")

    async def _test_chat_memory(self, client: ChatAPIClient, memory_phrase: str, confirmation_phrase: str):
        # Step 1: Store information
        store_prompt = f"My secret code is '{memory_phrase}'. Please confirm you have stored this code by responding ONLY with '{confirmation_phrase}' and nothing else."
        confirmation = await client.send_message(store_prompt)
        self.assertEqual(confirmation.strip().lower(), confirmation_phrase.lower(),
                         f"Memory store confirmation failed for {client.resolved_model_name}. Got: '{confirmation}'")

        # Step 2: Retrieve information
        retrieve_prompt = "What is my secret code? Respond ONLY with the code itself."
        retrieved_code = await client.send_message(retrieve_prompt)
        self.assertEqual(retrieved_code.strip().lower(), memory_phrase.lower(),
                         f"Memory retrieval failed for {client.resolved_model_name}. Got: '{retrieved_code}'")

    # OpenAI Chat Tests
    async def test_openai_chat_send_message_gpt4o(self):
        client = ChatAPIClient(model=OPENAI_CHAT_MODELS_TO_TEST[0])
        await self._test_send_message(client, "Paris")

    async def test_openai_chat_send_message_o3mini(self):
        client = ChatAPIClient(model=OPENAI_CHAT_MODELS_TO_TEST[1])
        await self._test_send_message(client, "Paris")

    async def test_openai_chat_memory_gpt4o(self):
        client = ChatAPIClient(model=OPENAI_CHAT_MODELS_TO_TEST[0])
        await self._test_chat_memory(client, "skyfall", "Code Stored")
    
    async def test_openai_chat_memory_o3mini(self):
        client = ChatAPIClient(model=OPENAI_CHAT_MODELS_TO_TEST[1])
        await self._test_chat_memory(client, "cascade", "Affirmative")

    # Gemini Chat Tests
    async def test_gemini_chat_send_message_flash(self):
        client = ChatAPIClient(model=GEMINI_CHAT_MODELS_TO_TEST[0])
        await self._test_send_message(client, "Paris")

    async def test_gemini_chat_send_message_pro(self):
        client = ChatAPIClient(model=GEMINI_CHAT_MODELS_TO_TEST[1])
        await self._test_send_message(client, "Paris")

    async def test_gemini_chat_memory_flash(self):
        client = ChatAPIClient(model=GEMINI_CHAT_MODELS_TO_TEST[0])
        await self._test_chat_memory(client, "sunrise", "Got it")
    
    async def test_gemini_chat_memory_pro(self):
        client = ChatAPIClient(model=GEMINI_CHAT_MODELS_TO_TEST[1])
        await self._test_chat_memory(client, "moonbeam", "Acknowledged")


class TestAssistantAPIClient(unittest.IsolatedAsyncioTestCase):
    
    # OpenAI Assistant Tests
    async def test_openai_assistant_interaction_and_memory(self):
        # This test combines creation, interaction, memory, and deletion for conciseness.
        client = AssistantAPIClient(model_name_for_creation=OPENAI_ASSISTANT_MODEL)
        await client.initialize() # Important if an existing assistant_id from .env should be used initially
        
        created_assistant_id: Optional[str] = None
        try:
            # Create Assistant
            unique_name = f"Test Assistant OpenAI {uuid.uuid4().hex[:8]}"
            # The model in create_assistant should be an OpenAI model like "gpt-4o", "gpt-3.5-turbo" etc.
            # OPENAI_ASSISTANT_MODEL should be a valid model string for OpenAI's assistant creation.
            asst_obj, thread_obj = await client.create_assistant(
                name=unique_name,
                instructions="You are a helpful bot. My secret number is 42. If I ask for the secret number, respond ONLY with the number.",
                model=OPENAI_ASSISTANT_MODEL
            )
            created_assistant_id = asst_obj.id
            self.assertIsNotNone(created_assistant_id)
            self.assertIsNotNone(thread_obj.id)
            current_thread_id = thread_obj.id

            # Interaction 1: Store implicit information (done via instructions) & basic query
            run_obj1 = await client.submit_message_to_assistant("Hello! Confirm you are ready by responding with 'Ready'.", thread_id_override=current_thread_id)
            completed_run1 = await client.wait_on_run(run_obj1, thread_obj) # Pass thread_obj
            self.assertEqual(completed_run1.status, "completed")
            messages1 = await client.get_response_messages(thread_id_override=current_thread_id)
            latest_content1 = client.get_latest_message_content(messages1)
            self.assertIsNotNone(latest_content1)
            self.assertIn("ready", latest_content1[0].lower(), f"Response did not contain 'Ready': {latest_content1[0]}")

            # Interaction 2: Retrieve memory
            run_obj2 = await client.submit_message_to_assistant("What is my secret number?", thread_id_override=current_thread_id)
            completed_run2 = await client.wait_on_run(run_obj2, thread_obj) # Pass thread_obj
            self.assertEqual(completed_run2.status, "completed")
            messages2 = await client.get_response_messages(thread_id_override=current_thread_id)
            latest_content2 = client.get_latest_message_content(messages2)
            self.assertIsNotNone(latest_content2)
            self.assertIn("42", latest_content2[0], f"Response did not contain '42': {latest_content2[0]}")

        finally:
            if created_assistant_id and client.api_type == "openai":
                # Need to ensure the client's impl still points to this assistant_id for deletion
                client.impl.assistant_id = created_assistant_id
                deleted = await client.delete_assistant()
                self.assertTrue(deleted, f"Failed to delete OpenAI assistant {created_assistant_id}")
                print(f"Cleaned up OpenAI assistant: {created_assistant_id}")


    # Gemini "Assistant" (Configuration) Tests
    async def test_gemini_assistant_interaction_and_memory(self):
        # For Gemini, "assistant" is a configuration. "Deletion" is conceptual (resetting state).
        # GEMINI_ASSISTANT_MODEL should be a Gemini model string like "gemeni-2.5-pro" which resolves to the full name.
        client = AssistantAPIClient(model_name_for_creation=GEMINI_ASSISTANT_MODEL)
        await client.initialize()
        
        try:
            # "Create" Assistant (configure)
            unique_name = f"Test Assistant Gemini {uuid.uuid4().hex[:8]}"
            # The model in create_assistant should be a Gemini model for Gemini client.
            asst_config, thread_id = await client.create_assistant(
                name=unique_name,
                instructions="You are a helpful bot. My secret fruit is 'mango'. If I ask for the secret fruit, respond ONLY with the fruit name.",
                model=GEMINI_ASSISTANT_MODEL # This should be a Gemini model name
            )
            self.assertIsNotNone(asst_config.get("id")) # Local conceptual ID
            self.assertIsNotNone(thread_id)

            # Interaction 1: Store implicit information & basic query
            run_info1 = await client.submit_message_to_assistant("Hi! Confirm you're set up by saying 'All set'.", thread_id_override=thread_id)
            completed_run1 = await client.wait_on_run(run_info1, thread_id) # thread_id for Gemini
            self.assertEqual(completed_run1.get("status"), "completed")
            messages1 = await client.get_response_messages(thread_id_override=thread_id)
            latest_content1 = client.get_latest_message_content(messages1) # Simulated messages
            self.assertIsNotNone(latest_content1)
            self.assertIn("all set", latest_content1[0].lower(), f"Response did not contain 'All set': {latest_content1[0]}")

            # Interaction 2: Retrieve memory
            run_info2 = await client.submit_message_to_assistant("What is my secret fruit?", thread_id_override=thread_id)
            completed_run2 = await client.wait_on_run(run_info2, thread_id) # thread_id for Gemini
            self.assertEqual(completed_run2.get("status"), "completed")
            messages2 = await client.get_response_messages(thread_id_override=thread_id)
            latest_content2 = client.get_latest_message_content(messages2)
            self.assertIsNotNone(latest_content2)
            self.assertIn("mango", latest_content2[0].lower(), f"Response did not contain 'mango': {latest_content2[0]}")

        finally:
            # Conceptual deletion for Gemini (resets internal state of the client's impl)
            if client.api_type == "google":
                deleted_conceptually = await client.delete_assistant()
                self.assertTrue(deleted_conceptually)
                print(f"Cleaned up (reset) Gemini 'assistant' config: {asst_config.get('id') if 'asst_config' in locals() else 'N/A'}")

if __name__ == '__main__':
    print("Starting GTA client unit tests. Ensure API keys are correctly set in ChatAPI/.env and AssistantAPI/.env")
    print(f"Attempting to run tests from: {current_script_dir}")
    print("These tests will make REAL API calls and may incur costs.")
    
    # Add the submodule root to sys.path to allow Python to find ChatAPI and AssistantAPI modules
    # This is often needed if you run `python test_gta_clients.py` directly.
    # If using `python -m unittest test_gta_clients.py` from the submodule root,
    # it might not be strictly necessary but doesn't hurt.
    if current_script_dir not in sys.path:
        sys.path.insert(0, current_script_dir)
        
    unittest.main()