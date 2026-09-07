"""
Unit tests for the retry logic in GTA ChatAPI and AssistantAPI implementations.

These tests mock the underlying SDK clients so no real API calls are made.
They validate:
  - Specific transient errors are retried (503, 429, connection errors).
  - Non-retryable errors are NOT retried (auth errors, bad requests).
  - The ``max_retries`` / ``retry_max_wait`` constructor parameters are respected.
  - History entries are NOT duplicated when a call is retried.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch, call

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_openai_response(text: str = "hello") -> MagicMock:
    """Build a minimal mock that looks like an openai ChatCompletion response."""
    msg = MagicMock()
    msg.content = text
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _make_gemini_response(text: str = "hello") -> MagicMock:
    """Build a minimal mock that looks like a google-genai GenerateContentResponse."""
    resp = MagicMock()
    resp.text = text
    return resp


# ---------------------------------------------------------------------------
# OpenAI Chat – retry tests
# ---------------------------------------------------------------------------
class TestOpenAIChatRetry(unittest.IsolatedAsyncioTestCase):

    def _make_client(self, max_retries: int = 3, retry_max_wait: float = 0.1) -> "OpenAIChatImplementation":
        from gta.ChatAPI.openai_chat_impl import OpenAIChatImplementation
        impl = OpenAIChatImplementation(
            api_key="test-key",
            model_name="gpt-4o",
            auto_close=False,
            max_retries=max_retries,
            retry_max_wait=retry_max_wait,
        )
        return impl

    async def test_retries_on_rate_limit_error(self):
        """send_message must retry on RateLimitError and succeed on the next attempt."""
        from gta.ChatAPI.openai_chat_impl import OpenAIChatImplementation
        from openai import RateLimitError

        impl = self._make_client(max_retries=3)

        rate_limit_exc = RateLimitError(
            message="rate limit",
            response=MagicMock(status_code=429, headers={}),
            body={"error": {"message": "rate limit"}},
        )
        success_resp = _make_openai_response("Paris")

        mock_create = AsyncMock(side_effect=[rate_limit_exc, success_resp])
        impl.client = MagicMock()
        impl.client.chat = MagicMock()
        impl.client.chat.completions = MagicMock()
        impl.client.chat.completions.create = mock_create

        result = await impl.send_message("What is the capital of France?")

        self.assertEqual(result, "Paris")
        self.assertEqual(mock_create.call_count, 2)
        # History should have exactly one user and one assistant entry (no duplicates)
        self.assertEqual(
            [(m["role"], m["content"]) for m in impl.history],
            [("user", "What is the capital of France?"), ("assistant", "Paris")],
        )

    async def test_retries_on_internal_server_error(self):
        """send_message must retry on InternalServerError (503)."""
        from gta.ChatAPI.openai_chat_impl import OpenAIChatImplementation
        from openai import InternalServerError

        impl = self._make_client(max_retries=3)

        server_err = InternalServerError(
            message="service unavailable",
            response=MagicMock(status_code=503, headers={}),
            body={"error": {"message": "service unavailable"}},
        )
        success_resp = _make_openai_response("Berlin")

        mock_create = AsyncMock(side_effect=[server_err, success_resp])
        impl.client = MagicMock()
        impl.client.chat = MagicMock()
        impl.client.chat.completions = MagicMock()
        impl.client.chat.completions.create = mock_create

        result = await impl.send_message("What is the capital of Germany?")

        self.assertEqual(result, "Berlin")
        self.assertEqual(mock_create.call_count, 2)

    async def test_no_duplicate_history_on_retry(self):
        """History entries must NOT be duplicated when a retried call eventually succeeds."""
        from gta.ChatAPI.openai_chat_impl import OpenAIChatImplementation
        from openai import RateLimitError

        impl = self._make_client(max_retries=4)

        rate_limit_exc = RateLimitError(
            message="rate limit",
            response=MagicMock(status_code=429, headers={}),
            body={"error": {"message": "rate limit"}},
        )
        success_resp = _make_openai_response("Madrid")

        # Fail twice then succeed
        mock_create = AsyncMock(side_effect=[rate_limit_exc, rate_limit_exc, success_resp])
        impl.client = MagicMock()
        impl.client.chat.completions.create = mock_create

        result = await impl.send_message("Capital of Spain?")

        self.assertEqual(result, "Madrid")
        # Exactly one user + one assistant entry
        roles = [m["role"] for m in impl.history]
        self.assertEqual(roles, ["user", "assistant"])

    async def test_respects_max_retries(self):
        """send_message must give up after max_retries total attempts."""
        from gta.ChatAPI.openai_chat_impl import OpenAIChatImplementation
        from openai import RateLimitError

        max_retries = 2
        impl = self._make_client(max_retries=max_retries)

        rate_limit_exc = RateLimitError(
            message="rate limit",
            response=MagicMock(status_code=429, headers={}),
            body={"error": {"message": "rate limit"}},
        )

        mock_create = AsyncMock(side_effect=rate_limit_exc)
        impl.client = MagicMock()
        impl.client.chat.completions.create = mock_create

        with self.assertRaises(RateLimitError):
            await impl.send_message("Any question")

        self.assertEqual(mock_create.call_count, max_retries)

    async def test_does_not_retry_auth_error(self):
        """AuthenticationError must NOT be retried (not a transient error)."""
        from gta.ChatAPI.openai_chat_impl import OpenAIChatImplementation
        from openai import AuthenticationError

        impl = self._make_client(max_retries=3)

        auth_err = AuthenticationError(
            message="invalid api key",
            response=MagicMock(status_code=401, headers={}),
            body={"error": {"message": "invalid api key"}},
        )

        mock_create = AsyncMock(side_effect=auth_err)
        impl.client = MagicMock()
        impl.client.chat.completions.create = mock_create

        with self.assertRaises(AuthenticationError):
            await impl.send_message("Any question")

        # Must NOT retry auth errors
        self.assertEqual(mock_create.call_count, 1)

    async def test_max_retries_configurable(self):
        """The max_retries parameter must be stored and accessible."""
        from gta.ChatAPI.openai_chat_impl import OpenAIChatImplementation

        impl = OpenAIChatImplementation(
            api_key="test-key",
            model_name="gpt-4o",
            max_retries=7,
            retry_max_wait=30.0,
        )
        self.assertEqual(impl.max_retries, 7)
        self.assertEqual(impl.retry_max_wait, 30.0)


# ---------------------------------------------------------------------------
# Gemini Chat – retry tests
# ---------------------------------------------------------------------------
class TestGeminiChatRetry(unittest.IsolatedAsyncioTestCase):

    def _make_client(self, max_retries: int = 3, retry_max_wait: float = 0.1) -> "GeminiChatImplementation":
        from gta.ChatAPI.gemini_chat_impl import GeminiChatImplementation
        with patch("gta.ChatAPI.gemini_chat_impl.genai.Client"):
            impl = GeminiChatImplementation(
                api_key="test-key",
                model_name="gemini-2.5-flash",
                max_retries=max_retries,
                retry_max_wait=retry_max_wait,
            )
        return impl

    async def test_retries_on_server_error_503(self):
        """send_message must retry on ServerError (503)."""
        from gta.ChatAPI.gemini_chat_impl import GeminiChatImplementation
        from google.genai.errors import ServerError

        impl = self._make_client(max_retries=3)

        server_err = ServerError(code=503, response_json={"error": {"message": "Service Unavailable"}})
        success_resp = _make_gemini_response("Bonjour!")

        mock_generate = AsyncMock(side_effect=[server_err, success_resp])
        impl.client = MagicMock()
        impl.client.aio = MagicMock()
        impl.client.aio.models = MagicMock()
        impl.client.aio.models.generate_content = mock_generate

        result = await impl.send_message("Say hello")

        self.assertEqual(result, "Bonjour!")
        self.assertEqual(mock_generate.call_count, 2)

    async def test_retries_on_client_error_429(self):
        """send_message must retry on ClientError with HTTP 429 (ResourceExhausted)."""
        from gta.ChatAPI.gemini_chat_impl import GeminiChatImplementation
        from google.genai.errors import ClientError

        impl = self._make_client(max_retries=3)

        quota_err = ClientError(code=429, response_json={"error": {"message": "Resource has been exhausted"}})
        success_resp = _make_gemini_response("Done!")

        mock_generate = AsyncMock(side_effect=[quota_err, success_resp])
        impl.client = MagicMock()
        impl.client.aio.models.generate_content = mock_generate

        result = await impl.send_message("Do something")

        self.assertEqual(result, "Done!")
        self.assertEqual(mock_generate.call_count, 2)

    async def test_no_duplicate_history_on_retry(self):
        """History entries must NOT be duplicated when a retried call eventually succeeds."""
        from gta.ChatAPI.gemini_chat_impl import GeminiChatImplementation
        from google.genai.errors import ServerError

        impl = self._make_client(max_retries=4)

        server_err = ServerError(code=503, response_json={"error": {"message": "unavailable"}})
        success_resp = _make_gemini_response("Answer")

        # Fail twice then succeed
        mock_generate = AsyncMock(side_effect=[server_err, server_err, success_resp])
        impl.client = MagicMock()
        impl.client.aio.models.generate_content = mock_generate

        result = await impl.send_message("Question")

        self.assertEqual(result, "Answer")
        # Exactly one user + one assistant entry (no duplicates)
        roles = [m["role"] for m in impl._history]
        self.assertEqual(roles, ["user", "assistant"])

    async def test_does_not_retry_client_error_401(self):
        """ClientError with 401 must NOT be retried."""
        from gta.ChatAPI.gemini_chat_impl import GeminiChatImplementation
        from google.genai.errors import ClientError

        impl = self._make_client(max_retries=3)

        auth_err = ClientError(code=401, response_json={"error": {"message": "invalid api key"}})

        mock_generate = AsyncMock(side_effect=auth_err)
        impl.client = MagicMock()
        impl.client.aio.models.generate_content = mock_generate

        with self.assertRaises(ClientError):
            await impl.send_message("Hello")

        self.assertEqual(mock_generate.call_count, 1)

    async def test_respects_max_retries(self):
        """send_message must give up after max_retries total attempts."""
        from gta.ChatAPI.gemini_chat_impl import GeminiChatImplementation
        from google.genai.errors import ServerError

        max_retries = 2
        impl = self._make_client(max_retries=max_retries)

        server_err = ServerError(code=503, response_json={"error": {"message": "unavailable"}})

        mock_generate = AsyncMock(side_effect=server_err)
        impl.client = MagicMock()
        impl.client.aio.models.generate_content = mock_generate

        with self.assertRaises(ServerError):
            await impl.send_message("Any question")

        self.assertEqual(mock_generate.call_count, max_retries)

    async def test_max_retries_configurable(self):
        """The max_retries and retry_max_wait parameters must be stored."""
        from gta.ChatAPI.gemini_chat_impl import GeminiChatImplementation

        impl = self._make_client(max_retries=8, retry_max_wait=120.0)
        self.assertEqual(impl.max_retries, 8)
        self.assertEqual(impl.retry_max_wait, 120.0)


# ---------------------------------------------------------------------------
# _giveup_gemini helper – unit tests
# ---------------------------------------------------------------------------
class TestGiveupGemini(unittest.TestCase):

    def setUp(self):
        from gta.ChatAPI.gemini_chat_impl import _giveup_gemini
        self._giveup = _giveup_gemini

    def test_server_error_503_is_not_giveup(self):
        from google.genai.errors import ServerError
        exc = ServerError(code=503, response_json={"error": {}})
        self.assertFalse(self._giveup(exc))

    def test_server_error_500_is_not_giveup(self):
        from google.genai.errors import ServerError
        exc = ServerError(code=500, response_json={"error": {}})
        self.assertFalse(self._giveup(exc))

    def test_client_error_429_is_not_giveup(self):
        from google.genai.errors import ClientError
        exc = ClientError(code=429, response_json={"error": {}})
        self.assertFalse(self._giveup(exc))

    def test_client_error_401_is_giveup(self):
        from google.genai.errors import ClientError
        exc = ClientError(code=401, response_json={"error": {}})
        self.assertTrue(self._giveup(exc))

    def test_client_error_400_is_giveup(self):
        from google.genai.errors import ClientError
        exc = ClientError(code=400, response_json={"error": {}})
        self.assertTrue(self._giveup(exc))

    def test_string_503_pattern_is_not_giveup(self):
        exc = Exception("503 service unavailable")
        self.assertFalse(self._giveup(exc))

    def test_string_429_pattern_is_not_giveup(self):
        exc = Exception("429 resource has been exhausted")
        self.assertFalse(self._giveup(exc))

    def test_generic_exception_is_giveup(self):
        exc = ValueError("something went wrong")
        self.assertTrue(self._giveup(exc))


# ---------------------------------------------------------------------------
# Gemini Assistant – retry tests
# ---------------------------------------------------------------------------
class TestGeminiAssistantRetry(unittest.IsolatedAsyncioTestCase):

    def _make_impl(self, max_retries: int = 3, retry_max_wait: float = 0.1):
        from gta.AssistantAPI.gemini_assistant_impl import GeminiAssistantImplementation
        with patch("gta.AssistantAPI.gemini_assistant_impl.genai.Client"):
            impl = GeminiAssistantImplementation(
                api_key="test-key",
                model_name="gemini-2.5-flash",
                max_retries=max_retries,
                retry_max_wait=retry_max_wait,
            )
        impl.thread_id = "thread-abc"
        impl.history["thread-abc"] = []
        return impl

    async def test_retries_on_server_error_503(self):
        from gta.AssistantAPI.gemini_assistant_impl import GeminiAssistantImplementation
        from google.genai.errors import ServerError

        impl = self._make_impl(max_retries=3)

        server_err = ServerError(code=503, response_json={"error": {"message": "unavailable"}})
        success_resp = _make_gemini_response("Done")

        mock_generate = AsyncMock(side_effect=[server_err, success_resp])
        impl.client = MagicMock()
        impl.client.aio.models.generate_content = mock_generate

        run = await impl.submit_message_to_assistant("Hello", "thread-abc")

        self.assertEqual(run["status"], "completed")
        self.assertEqual(mock_generate.call_count, 2)

    async def test_no_duplicate_history_on_retry(self):
        from gta.AssistantAPI.gemini_assistant_impl import GeminiAssistantImplementation
        from google.genai.errors import ServerError

        impl = self._make_impl(max_retries=4)

        server_err = ServerError(code=503, response_json={"error": {}})
        success_resp = _make_gemini_response("Answer")

        # Fail once, then succeed
        mock_generate = AsyncMock(side_effect=[server_err, success_resp])
        impl.client = MagicMock()
        impl.client.aio.models.generate_content = mock_generate

        await impl.submit_message_to_assistant("Question", "thread-abc")

        messages = impl.history["thread-abc"]
        roles = [m["role"] for m in messages]
        self.assertEqual(roles, ["user", "assistant"])

    async def test_uses_async_generate(self):
        """Gemini assistant must use the async API (aio.models), not the sync one."""
        from gta.AssistantAPI.gemini_assistant_impl import GeminiAssistantImplementation

        impl = self._make_impl()
        success_resp = _make_gemini_response("OK")

        mock_async_generate = AsyncMock(return_value=success_resp)
        impl.client = MagicMock()
        impl.client.aio.models.generate_content = mock_async_generate

        await impl.submit_message_to_assistant("Test async", "thread-abc")

        mock_async_generate.assert_called_once()

    async def test_max_retries_configurable(self):
        from gta.AssistantAPI.gemini_assistant_impl import GeminiAssistantImplementation

        impl = self._make_impl(max_retries=6, retry_max_wait=45.0)
        self.assertEqual(impl.max_retries, 6)
        self.assertEqual(impl.retry_max_wait, 45.0)


# ---------------------------------------------------------------------------
# High-level facade – retry config pass-through tests
# ---------------------------------------------------------------------------
class TestRetryConfigPassThrough(unittest.TestCase):

    def test_chat_api_client_passes_retry_config_to_openai(self):
        from gta.ChatAPI.chat_api import ChatAPIClient
        from gta.ChatAPI.openai_chat_impl import OpenAIChatImplementation
        from gta.model_definitions import OPENAI_API_KEY_ENV

        with patch.dict("os.environ", {OPENAI_API_KEY_ENV: "test-openai-key"}):
            client = ChatAPIClient(model="gpt-4o", provider="openai", max_retries=7, retry_max_wait=30.0)

        self.assertIsInstance(client.impl, OpenAIChatImplementation)
        self.assertEqual(client.impl.max_retries, 7)
        self.assertEqual(client.impl.retry_max_wait, 30.0)

    def test_chat_api_client_passes_retry_config_to_gemini(self):
        from gta.ChatAPI.chat_api import ChatAPIClient
        from gta.ChatAPI.gemini_chat_impl import GeminiChatImplementation
        from gta.model_definitions import GOOGLE_API_KEY_ENV

        with patch("gta.ChatAPI.gemini_chat_impl.genai.Client"), \
             patch.dict("os.environ", {GOOGLE_API_KEY_ENV: "test-google-key"}):
            client = ChatAPIClient(model="gemini-2.5-flash", provider="google", max_retries=8, retry_max_wait=45.0)

        self.assertIsInstance(client.impl, GeminiChatImplementation)
        self.assertEqual(client.impl.max_retries, 8)
        self.assertEqual(client.impl.retry_max_wait, 45.0)

    def test_assistant_api_client_passes_retry_config_to_openai(self):
        from gta.AssistantAPI.assistant_api import AssistantAPIClient
        from gta.AssistantAPI.openai_assistant_impl import OpenAIAssistantImplementation
        from gta.model_definitions import OPENAI_API_KEY_ENV

        with patch.dict("os.environ", {OPENAI_API_KEY_ENV: "test-openai-key"}):
            client = AssistantAPIClient(
                model_name_for_creation="gpt-4o", provider="openai",
                max_retries=4,
                retry_max_wait=20.0,
            )

        self.assertIsInstance(client.impl, OpenAIAssistantImplementation)
        self.assertEqual(client.impl.max_retries, 4)
        self.assertEqual(client.impl.retry_max_wait, 20.0)

    def test_assistant_api_client_passes_retry_config_to_gemini(self):
        from gta.AssistantAPI.assistant_api import AssistantAPIClient
        from gta.AssistantAPI.gemini_assistant_impl import GeminiAssistantImplementation
        from gta.model_definitions import GOOGLE_API_KEY_ENV

        with patch("gta.AssistantAPI.gemini_assistant_impl.genai.Client"), \
             patch.dict("os.environ", {GOOGLE_API_KEY_ENV: "test-google-key"}):
            client = AssistantAPIClient(
                model_name_for_creation="gemini-2.5-flash", provider="google",
                max_retries=5,
                retry_max_wait=25.0,
            )

        self.assertIsInstance(client.impl, GeminiAssistantImplementation)
        self.assertEqual(client.impl.max_retries, 5)
        self.assertEqual(client.impl.retry_max_wait, 25.0)

    def test_default_max_retries_chat(self):
        """ChatAPIClient must have a sensible default max_retries of 5."""
        from gta.ChatAPI.chat_api import ChatAPIClient
        from gta.model_definitions import OPENAI_API_KEY_ENV

        with patch.dict("os.environ", {OPENAI_API_KEY_ENV: "test-key"}):
            client = ChatAPIClient(model="gpt-4o", provider="openai")

        self.assertEqual(client.impl.max_retries, 5)

    def test_default_max_retries_assistant(self):
        """AssistantAPIClient must have a sensible default max_retries of 3."""
        from gta.AssistantAPI.assistant_api import AssistantAPIClient
        from gta.model_definitions import OPENAI_API_KEY_ENV

        with patch.dict("os.environ", {OPENAI_API_KEY_ENV: "test-key"}):
            client = AssistantAPIClient(model_name_for_creation="gpt-4o", provider="openai")

        self.assertEqual(client.impl.max_retries, 3)


if __name__ == "__main__":
    unittest.main()
