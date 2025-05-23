import sys
import unittest
import uuid
from typing import Optional
from dotenv import load_dotenv
from pathlib import Path

# Path setup
current_dir = Path(__file__).resolve().parent
project_root = current_dir 

central_env_path_test_dir = current_dir / ".env"
central_env_path_project_root = project_root / ".env" # Common location
chatapi_specific_env = project_root / "ChatAPI" / ".env"
assistantapi_specific_env = project_root / "AssistantAPI" / ".env"

loaded_env = False
if central_env_path_test_dir.exists():
    load_dotenv(dotenv_path=central_env_path_test_dir, override=True)
    print(f"Central .env file loaded from test directory: {central_env_path_test_dir}")
    loaded_env = True
elif central_env_path_project_root.exists():
    load_dotenv(dotenv_path=central_env_path_project_root, override=True)
    print(f"Central .env file loaded from project root: {central_env_path_project_root}")
    loaded_env = True
else: # Fallback to package-specific if main ones not found (as per original prerequisites)
    if chatapi_specific_env.exists():
        load_dotenv(dotenv_path=chatapi_specific_env, override=True)
        print(f"ChatAPI specific .env loaded from: {chatapi_specific_env}")
        loaded_env = True # Counts as loaded for the purpose of the warning
    if assistantapi_specific_env.exists():
        load_dotenv(dotenv_path=assistantapi_specific_env, override=True)
        print(f"AssistantAPI specific .env loaded from: {assistantapi_specific_env}")
        loaded_env = True

if not loaded_env:
    print(f"WARNING: No .env file found in standard locations ({central_env_path_test_dir}, {central_env_path_project_root}, etc.). "
          "Tests will rely on shell environment variables.")
    
sys.path.insert(0, str(project_root))

from ChatAPI.chat_api import ChatAPIClient  # noqa: E402
from AssistantAPI.assistant_api import AssistantAPIClient as AssistantAPIClientFacade # Renamed to avoid clash with test class  # noqa: E402

# Configuration for tests
OPENAI_CHAT_MODELS = ["gpt-4o", "o3-mini"]
# For ChatAPI tests, use Flash for "Pro" slot if Pro quota is an issue
GEMINI_CHAT_MODELS = ["gemeni-2.5-flash"] #, "gemeni-2.5-pro"] 

OPENAI_ASSISTANT_MODEL = "gpt-4o"
# For AssistantAPI, use Pro to test the Pro->Flash fallback mechanism
GEMINI_ASSISTANT_MODEL = "gemeni-2.5-pro"


class _ChatMixin:
    async def _expect_capital_of_france(self, client: ChatAPIClient) -> None:
        response = await client.send_message(
            "What is the capital of France? Respond with only the city name."
        )
        self.assertIsNotNone(response, "Response should not be None")
        self.assertEqual(response.strip().lower(), "paris")

    async def _roundtrip_memory(self, client: ChatAPIClient, fact_keyword: str, ack_phrase: str) -> None:
        """Store *fact_keyword* then confirm retrieval using a more neutral prompt."""
        fact_to_remember = f"For this conversation, please remember that my special keyword is '{fact_keyword}'."
        confirmation_prompt = f"{fact_to_remember} Can you confirm you will remember this by responding only with '{ack_phrase}'?"
        
        print(f"\n[ChatMemoryTest] Client: {getattr(client, 'model', 'N/A')}, Keyword: '{fact_keyword}'") # More info
        print(f"[ChatMemoryTest] Storing fact with prompt: '{confirmation_prompt}'")
        confirm_response = await client.send_message(confirmation_prompt)
        print(f"[ChatMemoryTest] Confirmation response: '{confirm_response}'")
        self.assertIsNotNone(confirm_response)
        self.assertEqual(confirm_response.strip().lower().rstrip('.'), ack_phrase.lower())

        retrieval_prompt = "What is the special keyword I asked you to remember for this conversation? Respond only with the keyword itself."
        print(f"[ChatMemoryTest] Retrieving fact with prompt: '{retrieval_prompt}'")
        retrieved_response = await client.send_message(retrieval_prompt)
        print(f"[ChatMemoryTest] Retrieved response: '{retrieved_response}'")
        self.assertIsNotNone(retrieved_response)
        self.assertEqual(retrieved_response.strip().lower().rstrip('.'), fact_keyword.lower())

class TestChatAPIClient(_ChatMixin, unittest.IsolatedAsyncioTestCase):
    # OpenAI models
    async def test_openai_gpt4o_basic(self):
        await self._expect_capital_of_france(ChatAPIClient(model=OPENAI_CHAT_MODELS[0]))

    async def test_openai_o3mini_basic(self):
        await self._expect_capital_of_france(ChatAPIClient(model=OPENAI_CHAT_MODELS[1]))

    async def test_openai_gpt4o_memory(self):
        client = ChatAPIClient(model=OPENAI_CHAT_MODELS[0]) # Create client once
        await self._roundtrip_memory(client, "skyfall", "keyword received")

    async def test_openai_o3mini_memory(self):
        client = ChatAPIClient(model=OPENAI_CHAT_MODELS[1]) # Create client once
        await self._roundtrip_memory(client, "cascade", "understood")

    # Gemini models
    async def test_gemini_flash_basic(self):
        await self._expect_capital_of_france(ChatAPIClient(model=GEMINI_CHAT_MODELS[0]))

    async def test_gemini_pro_basic_via_flash(self): # Name reflects it uses Flash due to GEMINI_CHAT_MODELS setting
        await self._expect_capital_of_france(ChatAPIClient(model=GEMINI_CHAT_MODELS[1]))

    async def test_gemini_flash_memory(self):
        client = ChatAPIClient(model=GEMINI_CHAT_MODELS[0])
        await self._roundtrip_memory(client, "sunrise", "got it")

    async def test_gemini_pro_memory_via_flash(self): # Name reflects it uses Flash
        client = ChatAPIClient(model=GEMINI_CHAT_MODELS[1])
        await self._roundtrip_memory(client, "moonbeam", "acknowledged")


class TestAssistantAPIClient(unittest.IsolatedAsyncioTestCase):
    # Helper for assistant lifecycle tests
    async def _assistant_flow(
        self, client: AssistantAPIClientFacade, *,
        ready_confirm_phrase: str, secret_item_prompt: str, secret_item_expected: str,
    ) -> None:
        self.assertIsNotNone(client.thread_id, "_assistant_flow requires client.thread_id to be set by init_assistant.")

        greeting_prompt = f"Hello! Please confirm you are ready by responding only with '{ready_confirm_phrase}'."
        print(f"\n[AssistantTest] Client Model: {client.resolved_model_name}, Thread: {client.thread_id}")
        print(f"[AssistantTest] Sending greeting: '{greeting_prompt}'")
        await client.start_run(user_message=greeting_prompt)
        await client.wait_for_run_completion()
        latest_response = await client.get_latest_response()
        print(f"[AssistantTest] Greeting response: '{latest_response}'")
        self.assertIsNotNone(latest_response, "Greeting response should not be None.")
        self.assertIn(ready_confirm_phrase.lower(), latest_response.lower().strip().rstrip("."))

        print(f"[AssistantTest] Asking for secret: '{secret_item_prompt}'")
        await client.start_run(user_message=secret_item_prompt)
        await client.wait_for_run_completion()
        secret_response = await client.get_latest_response()
        print(f"[AssistantTest] Secret response: '{secret_response}'")
        self.assertIsNotNone(secret_response, "Secret response should not be None.")
        self.assertEqual(secret_response.strip().lower().rstrip("."), secret_item_expected.lower())

    async def test_openai_assistant_lifecycle(self):
        client = AssistantAPIClientFacade(model_name_for_creation=OPENAI_ASSISTANT_MODEL)
        secret_number = "42"
        assistant_name = f"Test OpenAI Lifecycle {uuid.uuid4().hex[:6]}"
        assistant_instructions = (
            f"You are a test assistant. My secret number is {secret_number}. "
            "If I ask for my secret number, reply only with the number itself."
        )
        
        created_assistant_id: Optional[str] = None
        try:
            await client.init_assistant(
                name=assistant_name,
                instructions=assistant_instructions,
                model_override=OPENAI_ASSISTANT_MODEL
            )
            created_assistant_id = client.assistant_id
            self.assertIsNotNone(created_assistant_id, "OpenAI assistant ID should be set after init.")
            self.assertIsNotNone(client.thread_id, "OpenAI thread ID should be set after init.")

            await self._assistant_flow(
                client,
                ready_confirm_phrase="Affirmative",
                secret_item_prompt="What is my secret number?",
                secret_item_expected=secret_number,
            )
        finally:
            if created_assistant_id: # Ensure an assistant was actually created before trying to delete
                print(f"[AssistantTest] Cleaning up OpenAI assistant: {created_assistant_id}")
                self.assertTrue(await client.cleanup_client(keep_conversations=True), "OpenAI client cleanup should succeed.")
            else:
                 print("[AssistantTest] No OpenAI assistant ID was created, skipping cleanup.")


    async def test_gemini_assistant_lifecycle(self):
        # This test uses GEMINI_ASSISTANT_MODEL="gemeni-2.5-pro" to test fallback
        client = AssistantAPIClientFacade(model_name_for_creation=GEMINI_ASSISTANT_MODEL)
        secret_fruit = "mango"
        assistant_name = f"Test Gemini Lifecycle {uuid.uuid4().hex[:6]}"
        assistant_instructions = (
            f"You are a test assistant. My secret fruit is '{secret_fruit}'. "
            "If I ask for my secret fruit, reply only with the fruit name itself."
        )
        
        created_assistant_id: Optional[str] = None # Gemini uses a local ID
        try:
            await client.init_assistant(
                name=assistant_name,
                instructions=assistant_instructions,
                model_override=GEMINI_ASSISTANT_MODEL 
            )
            created_assistant_id = client.assistant_id # This is the local_assistant_id for Gemini
            self.assertIsNotNone(created_assistant_id, "Gemini assistant ID should be set after init.")
            self.assertIsNotNone(client.thread_id, "Gemini thread ID should be set after init.")

            await self._assistant_flow(
                client,
                ready_confirm_phrase="All systems go",
                secret_item_prompt="What is my secret fruit?",
                secret_item_expected=secret_fruit,
            )
            # Verify if fallback occurred if Pro was used initially
            if "pro" in GEMINI_ASSISTANT_MODEL.lower() and client.impl.is_on_fallback_model:
                print(f"[AssistantTest] Gemini Fallback Occurred: Test ran on {client.impl.current_model_name}")
            elif "pro" in GEMINI_ASSISTANT_MODEL.lower():
                 print(f"[AssistantTest] Gemini Test: Ran on primary model {client.impl.current_model_name} (no fallback or Pro succeeded).")


        finally:
            if created_assistant_id:
                print(f"[AssistantTest] Cleaning up Gemini assistant config: {created_assistant_id}")
                self.assertTrue(await client.cleanup_client(keep_conversations=True), "Gemini client cleanup (reset) should succeed.")
            else:
                print("[AssistantTest] No Gemini assistant ID was configured, skipping cleanup.")

if __name__ == "__main__":
    # For verbose output from tests if run directly
    # logging.basicConfig(stream=sys.stderr, level=logging.DEBUG) # Add this for debugging tests
    unittest.main()