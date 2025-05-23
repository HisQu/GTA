import sys
import unittest
import uuid
import logging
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

# Configure logging for tests
test_log_dir = project_root / "logs" / "test_runs"
test_log_dir.mkdir(parents=True, exist_ok=True)

test_logger = logging.getLogger("TestGTAClient")
test_logger.setLevel(logging.DEBUG) # Set to INFO for less verbosity

fh = logging.FileHandler(test_log_dir / "test_gta_clients.log")
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter)
test_logger.addHandler(fh)

loaded_env = False
if central_env_path_test_dir.exists():
    load_dotenv(dotenv_path=central_env_path_test_dir, override=True)
    test_logger.info(f"Central .env file loaded from test directory: {central_env_path_test_dir}")
    loaded_env = True
elif central_env_path_project_root.exists():
    load_dotenv(dotenv_path=central_env_path_project_root, override=True)
    test_logger.info(f"Central .env file loaded from project root: {central_env_path_project_root}")
    loaded_env = True
else: # Fallback to package-specific if main ones not found (as per original prerequisites)
    if chatapi_specific_env.exists():
        load_dotenv(dotenv_path=chatapi_specific_env, override=True)
        test_logger.info(f"ChatAPI specific .env loaded from: {chatapi_specific_env}")
        loaded_env = True # Counts as loaded for the purpose of the warning
    if assistantapi_specific_env.exists():
        load_dotenv(dotenv_path=assistantapi_specific_env, override=True)
        test_logger.info(f"AssistantAPI specific .env loaded from: {assistantapi_specific_env}")
        loaded_env = True

if not loaded_env:
    test_logger.info(f"WARNING: No .env file found in standard locations ({central_env_path_test_dir}, {central_env_path_project_root}, etc.). "
          "Tests will rely on shell environment variables.")
    
sys.path.insert(0, str(project_root))

from ChatAPI.chat_api import ChatAPIClient  # noqa: E402
from AssistantAPI.assistant_api import AssistantAPIClient as AssistantAPIClientFacade # Renamed to avoid clash with test class  # noqa: E402

# Configuration for tests
OPENAI_CHAT_MODELS = ["gpt-4o", "o3-mini"]
GEMINI_CHAT_MODELS = ["gemeni-2.5-flash"]#, "gemeni-2.5-pro"]

OPENAI_ASSISTANT_MODEL = "gpt-4o"
GEMINI_ASSISTANT_MODEL = "gemeni-2.5-flash" #"gemeni-2.5-pro"

class TestChatAPIClient(unittest.IsolatedAsyncioTestCase):
    # Helper method directly in the class
    async def _expect_capital_of_france(self, model_name: str) -> None:
        test_logger.info(f"\n[ChatAPIClientTest] Testing basic response for model: {model_name}")
        try:
            client = ChatAPIClient(model=model_name)
            response = await client.send_message(
                "What is the capital of France? Respond with only the city name."
            )
            self.assertIsNotNone(response, f"Response from {model_name} should not be None")
            # Adding a strip for potential leading/trailing newlines from some models
            self.assertEqual(response.strip().lower().rstrip("."), "paris", f"Model {model_name} failed to provide the correct capital. Got: '{response}'")
        except Exception as e:
            self.fail(f"Test for model {model_name} failed with exception: {e}")

# Factory for creating test methods for ChatAPIClient basic tests
def _create_chat_api_basic_test(model_name: str):
    async def test_case(self):
        await self._expect_capital_of_france(model_name)
    return test_case

# Dynamically add test methods to TestChatAPIClient
_models_to_test_chat_api = []
if OPENAI_CHAT_MODELS:
    for model_id in OPENAI_CHAT_MODELS:
        _models_to_test_chat_api.append({"provider": "openai", "id": model_id})
if GEMINI_CHAT_MODELS:
    for model_id in GEMINI_CHAT_MODELS:
        _models_to_test_chat_api.append({"provider": "gemini", "id": model_id})

if not _models_to_test_chat_api:
    test_logger.info("WARNING: No models specified in OPENAI_CHAT_MODELS or GEMINI_CHAT_MODELS for TestChatAPIClient. No basic ChatAPI tests will be generated.")
else:
    for model_info in _models_to_test_chat_api:
        provider = model_info["provider"]
        model_id = model_info["id"]
        # Sanitize model_id for a valid method name
        sanitized_model_id = model_id.replace('-', '_').replace('.', '_')
        test_method_name = f'test_{provider}_basic_{sanitized_model_id}'
        generated_function = _create_chat_api_basic_test(model_id)
        setattr(TestChatAPIClient, test_method_name, generated_function)
        test_logger.info(f"Dynamically created ChatAPI test: {test_method_name}")


class TestAssistantAPIClient(unittest.IsolatedAsyncioTestCase):
    # Helper for assistant lifecycle tests
    async def _assistant_flow(
        self, client: AssistantAPIClientFacade, *,
        ready_confirm_phrase: str, secret_item_prompt: str, secret_item_expected: str,
    ) -> None:
        self.assertIsNotNone(client.thread_id, "_assistant_flow requires client.thread_id to be set by init_assistant.")

        greeting_prompt = f"Hello! Please confirm you are ready by responding only with '{ready_confirm_phrase}'."
        test_logger.info(f"\n[AssistantTest] Client Model: {client.resolved_model_name}, Thread: {client.thread_id}")
        test_logger.info(f"[AssistantTest] Sending greeting: '{greeting_prompt}'")
        await client.start_run(user_message=greeting_prompt)
        await client.wait_for_run_completion()
        latest_response = await client.get_latest_response()
        test_logger.info(f"[AssistantTest] Greeting response: '{latest_response}'")
        self.assertIsNotNone(latest_response, "Greeting response should not be None.")
        self.assertIn(ready_confirm_phrase.lower(), latest_response.lower().strip().rstrip("."))

        test_logger.info(f"[AssistantTest] Asking for secret: '{secret_item_prompt}'")
        await client.start_run(user_message=secret_item_prompt)
        await client.wait_for_run_completion()
        secret_response = await client.get_latest_response()
        test_logger.info(f"[AssistantTest] Secret response: '{secret_response}'")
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
                test_logger.info(f"[AssistantTest] Cleaning up OpenAI assistant: {created_assistant_id}")
                self.assertTrue(await client.cleanup_client(keep_conversations=True), "OpenAI client cleanup should succeed.")
            else:
                 test_logger.info("[AssistantTest] No OpenAI assistant ID was created, skipping cleanup.")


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
                test_logger.info(f"[AssistantTest] Gemini Fallback Occurred: Test ran on {client.impl.current_model_name}")
            elif "pro" in GEMINI_ASSISTANT_MODEL.lower():
                 test_logger.info(f"[AssistantTest] Gemini Test: Ran on primary model {client.impl.current_model_name} (no fallback or Pro succeeded).")


        finally:
            if created_assistant_id:
                test_logger.info(f"[AssistantTest] Cleaning up Gemini assistant config: {created_assistant_id}")
                self.assertTrue(await client.cleanup_client(keep_conversations=True), "Gemini client cleanup (reset) should succeed.")
            else:
                test_logger.info("[AssistantTest] No Gemini assistant ID was configured, skipping cleanup.")

if __name__ == "__main__":
    # For verbose output from tests if run directly
    # logging.basicConfig(stream=sys.stderr, level=logging.DEBUG) # Add this for debugging tests
    unittest.main()