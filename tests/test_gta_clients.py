import sys
import unittest
import uuid
import logging
import os
from typing import Optional
from dotenv import load_dotenv
from pathlib import Path

# ---------------------------------------------------------------------------
# Path & Environment Configuration
# ---------------------------------------------------------------------------
# Get the directory where this test script lives (tests/)
current_dir = Path(__file__).resolve().parent
# Go up one level to find the actual project root (GTA/)
project_root = current_dir.parent

central_env_path_test_dir = current_dir / ".env"
central_env_path_project_root = project_root / ".env" # Common location
chatapi_specific_env = project_root / "ChatAPI" / ".env"
assistantapi_specific_env = project_root / "AssistantAPI" / ".env"

# ---------------------------------------------------------------------------
# Centralized Logging Configuration
# ---------------------------------------------------------------------------
# This setup ensures the test script manages ALL logging.
# It captures logs from the 'gta' library and writes them here.
test_log_dir = project_root / "logs" / "test_runs"
test_log_dir.mkdir(parents=True, exist_ok=True)
log_file_path = test_log_dir / "test_gta_clients.log"

# Configure ROOT logger to catch EVERYTHING (gta.* and TestGTAClient)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file_path, mode='w', encoding='utf-8'), # Writes to file
        logging.StreamHandler(sys.stdout) # Writes to console
    ],
    force=True # Ensures this overwrites any previous config from imports
)

# Tweak specific levels
# 'gta': INFO (Clean library logs)
# 'TestGTAClient': DEBUG (Detailed test flow logs)
logging.getLogger("gta").setLevel(logging.INFO)
test_logger = logging.getLogger("TestGTAClient")
test_logger.setLevel(logging.DEBUG)

# ---------------------------------------------------------------------------
# Environment Loading
# ---------------------------------------------------------------------------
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
        loaded_env = True 
    if assistantapi_specific_env.exists():
        load_dotenv(dotenv_path=assistantapi_specific_env, override=True)
        test_logger.info(f"AssistantAPI specific .env loaded from: {assistantapi_specific_env}")
        loaded_env = True

if not loaded_env:
    test_logger.warning(f"WARNING: No .env file found in standard locations ({central_env_path_test_dir}, {central_env_path_project_root}). "
          "Tests will rely on shell environment variables.")
    
# Ensure we can import from src directory
sys.path.insert(0, str(project_root / "src"))

from gta.ChatAPI.chat_api import ChatAPIClient  # noqa: E402
from gta.AssistantAPI.assistant_api import AssistantAPIClient as AssistantAPIClientFacade # Renamed to avoid clash with test class  # noqa: E402

# ---------------------------------------------------------------------------
# Test Models Configuration
# ---------------------------------------------------------------------------
# We expand this list to cover legacy, current, and the new GPT-5 family
OPENAI_CHAT_MODELS = [
    "gpt-4o", 
    "o3-mini", 
    "gpt-5.2",       # New Flagship
    "gpt-5-mini",    # New Workhorse
    "gpt-5-nano"     # New Efficiency
]
GEMINI_CHAT_MODELS = ["gemini-2.5-flash", "gemini-3-flash-preview"] # Keeps cost low, add pro if needed
KISSKI_CHAT_MODELS = ["qwen3.6-35b-a3b"]

OPENAI_ASSISTANT_MODELS = [
    "gpt-4o",        # Baseline
    "gpt-5.2",       # Flagship test
    "gpt-5-mini",    # Speed test
    "o3-mini",        # Reasoning test
    "gpt-5-nano"     # New Efficiency
]
GEMINI_ASSISTANT_MODELS = ["gemini-2.5-flash", "gemini-3-flash-preview"]
KISSKI_ASSISTANT_MODELS = ["qwen3.6-35b-a3b"]


# ---------------------------------------------------------------------------
# Chat API Tests
# ---------------------------------------------------------------------------
class TestChatAPIClient(unittest.IsolatedAsyncioTestCase):
    # Helper method directly in the class
    async def _expect_capital_of_france(self, model_name: str, provider: str) -> None:
        """
        Validates the public signature: client.send_message(str) -> str
        Also enforces deterministic resource cleanup.
        """
        test_logger.info(f"Testing basic response for model: {model_name}")

        prompt = "What is the capital of France? Respond with only the city name."
        test_logger.debug(f"Sending prompt to {model_name}: '{prompt}'")

        try:
            async with ChatAPIClient(model=model_name, provider=provider) as client:
                response = await client.send_message(prompt)

            test_logger.info(f"Received response from {model_name}: '{response}'")

            self.assertIsNotNone(response, f"Response from {model_name} should not be None")
            self.assertIn(
                "paris",
                response.strip().lower(),
                f"Model {model_name} failed to provide the correct capital. Got: '{response}'",
            )

        except Exception as e:
            test_logger.error(f"Test for model {model_name} failed with exception: {e}", exc_info=True)
            self.fail(f"Test for model {model_name} failed with exception: {e}")

# Factory for creating test methods for ChatAPIClient basic tests
def _create_chat_api_basic_test(model_name: str, provider: str):
    async def test_case(self):
        await self._expect_capital_of_france(model_name, provider)
    return test_case

# Dynamically add test methods to TestChatAPIClient
_models_to_test_chat_api = []
if OPENAI_CHAT_MODELS:
    for model_id in OPENAI_CHAT_MODELS:
        _models_to_test_chat_api.append({"provider": "openai", "id": model_id})
if GEMINI_CHAT_MODELS:
    for model_id in GEMINI_CHAT_MODELS:
        _models_to_test_chat_api.append({"provider": "google", "id": model_id})
if KISSKI_CHAT_MODELS:
    for model_id in KISSKI_CHAT_MODELS:
        _models_to_test_chat_api.append({"provider": "kisski", "id": model_id})

if not _models_to_test_chat_api:
    test_logger.info("WARNING: No models specified in OPENAI_CHAT_MODELS, GEMINI_CHAT_MODELS, or KISSKI_CHAT_MODELS for TestChatAPIClient. No basic ChatAPI tests will be generated.")
else:
    for model_info in _models_to_test_chat_api:
        provider = model_info["provider"]
        model_id = model_info["id"]
        # Sanitize model_id for a valid method name
        sanitized_model_id = model_id.replace('-', '_').replace('.', '_')
        test_method_name = f'test_{provider}_basic_{sanitized_model_id}'
        generated_function = _create_chat_api_basic_test(model_id, provider)
        setattr(TestChatAPIClient, test_method_name, generated_function)
        test_logger.info(f"Dynamically created ChatAPI test: {test_method_name}")


# ---------------------------------------------------------------------------
# Assistant API Tests
# ---------------------------------------------------------------------------
class TestAssistantAPIClient(unittest.IsolatedAsyncioTestCase):
    
    async def _assistant_flow(
        self, client: AssistantAPIClientFacade, *,
        ready_confirm_phrase: str, secret_item_prompt: str, secret_item_expected: str,
    ) -> None:
        """
        Validates the strict public interface of the Assistant API.
        If this passes, user code relying on these methods is safe.
        """
        self.assertIsNotNone(client.thread_id, "_assistant_flow requires client.thread_id to be set by init_assistant.")

        greeting_prompt = f"Hello! Please confirm you are ready by responding only with '{ready_confirm_phrase}'."
        test_logger.info(f"[AssistantTest] Client Model: {client.resolved_model_name}, Thread: {client.thread_id}") 
        test_logger.info(f"[AssistantTest] Sending greeting: '{greeting_prompt}'")
        
        # PUBLIC API CALL: start_run
        await client.start_run(user_message=greeting_prompt)
        
        # PUBLIC API CALL: wait_for_run_completion
        await client.wait_for_run_completion()
        
        # PUBLIC API CALL: get_latest_response
        latest_response = await client.get_latest_response()
        
        test_logger.info(f"[AssistantTest] Greeting response: '{latest_response}'")
        self.assertIsNotNone(latest_response, "Greeting response should not be None.")
        # Allow for slight variations in punctuation if model adds it.
        self.assertIn(ready_confirm_phrase.lower(), latest_response.lower().strip().rstrip("."))

        test_logger.info(f"[AssistantTest] Asking for secret: '{secret_item_prompt}'")
        
        # PUBLIC API CALL: start_run (Second Turn)
        await client.start_run(user_message=secret_item_prompt)
        await client.wait_for_run_completion()
        secret_response = await client.get_latest_response()
        
        test_logger.info(f"[AssistantTest] Secret response: '{secret_response}'")
        self.assertIsNotNone(secret_response, "Secret response should not be None.")
        self.assertIn(secret_item_expected.lower(), secret_response.strip().lower())


# Factory for creating test methods for AssistantAPIClient lifecycle tests
def _create_assistant_lifecycle_test(model_name_for_creation: str, provider_type: str):
    async def test_case(self: TestAssistantAPIClient):
        test_logger.info(f"Starting Assistant Lifecycle Test for {provider_type} model: {model_name_for_creation}")

        client = AssistantAPIClientFacade(model_name_for_creation=model_name_for_creation, provider=provider_type)

        # Define secrets and prompts
        secret_value = f"secret_{model_name_for_creation.replace('-', '_')[:10]}"
        assistant_name = f"Test {provider_type} Lifecycle {model_name_for_creation} {uuid.uuid4().hex[:4]}"
        assistant_instructions = (
            f"You are a test assistant for model {model_name_for_creation}. My special value is '{secret_value}'. "
            f"If I ask for my special value, reply only with '{secret_value}'."
        )
        ready_phrase = f"{model_name_for_creation} ready"

        created_assistant_id: Optional[str] = None
        try:
            # PUBLIC API CALL: init_assistant
            await client.init_assistant(
                name=assistant_name,
                instructions=assistant_instructions,
                model_override=model_name_for_creation
            )
            created_assistant_id = client.assistant_id
            
            # Verify internal state consistency
            self.assertIsNotNone(created_assistant_id, f"{provider_type} assistant ID ({model_name_for_creation}) should be set after init.")
            self.assertIsNotNone(client.thread_id, f"{provider_type} thread ID ({model_name_for_creation}) should be set after init.")

            # Run the conversation flow
            await self._assistant_flow(
                client,
                ready_confirm_phrase=ready_phrase,
                secret_item_prompt="What is my special value?",
                secret_item_expected=secret_value,
            )

            # Specific check for Gemini Pro fallback logs (optional verification)
            if provider_type == "gemini" and "pro" in model_name_for_creation.lower():
                if hasattr(client.impl, 'is_on_fallback_model') and client.impl.is_on_fallback_model:
                    test_logger.info(f"[AssistantTest] Gemini Fallback: Ran on {client.impl.current_model_name}")
                else:
                    test_logger.info(f"[AssistantTest] Gemini Normal: Ran on {client.impl.current_model_name}")

        except Exception as e:
            test_logger.error(f"Assistant lifecycle test for {model_name_for_creation} failed.", exc_info=True)
            self.fail(f"Assistant lifecycle test for {model_name_for_creation} failed: {e}")
        finally:
            test_logger.info(f"[AssistantTest] Cleaning up {provider_type} client")
            cleanup_success = await client.cleanup_client(keep_conversations=True)
            self.assertTrue(
                cleanup_success,
                f"{provider_type} client cleanup ({model_name_for_creation}) should succeed.",
            )
    return test_case

# Dynamically add test methods to TestAssistantAPIClient
_models_to_test_assistant_api = []

if OPENAI_ASSISTANT_MODELS:
    for model_id in OPENAI_ASSISTANT_MODELS:
        _models_to_test_assistant_api.append({"provider": "openai", "id": model_id})
if GEMINI_ASSISTANT_MODELS:
    for model_id in GEMINI_ASSISTANT_MODELS:
        _models_to_test_assistant_api.append({"provider": "google", "id": model_id})
if KISSKI_ASSISTANT_MODELS:
    for model_id in KISSKI_ASSISTANT_MODELS:
        _models_to_test_assistant_api.append({"provider": "kisski", "id": model_id})

if not _models_to_test_assistant_api:
    test_logger.info("WARNING: No models specified in OPENAI_ASSISTANT_MODELS, GEMINI_ASSISTANT_MODELS, or KISSKI_ASSISTANT_MODELS. No AssistantAPI lifecycle tests will be generated.")
else:
    for model_info in _models_to_test_assistant_api:
        provider = model_info["provider"]
        model_id = model_info["id"]
        # Sanitize model_id for a valid method name
        sanitized_model_id = model_id.replace('-', '_').replace('.', '_')
        test_method_name = f'test_{provider}_assistant_lifecycle_{sanitized_model_id}'
        
        # Use the correct factory function here
        generated_function = _create_assistant_lifecycle_test(model_id, provider) 
        setattr(TestAssistantAPIClient, test_method_name, generated_function)
        test_logger.info(f"Dynamically created AssistantAPI test: {test_method_name}")


if __name__ == "__main__":
    # Standard boilerplate to run the tests
    unittest.main()
