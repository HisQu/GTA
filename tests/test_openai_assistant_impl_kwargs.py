import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from openai import RateLimitError

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from gta.AssistantAPI.openai_assistant_impl import OpenAIAssistantImplementation  # noqa: E402


def _make_response() -> MagicMock:
    resp = MagicMock()
    resp.id = "resp-1"
    resp.status = "completed"
    resp.model = "gpt-4o"
    resp.usage = None
    resp.output = []
    return resp


class TestOpenAIAssistantCreateKwargs(unittest.IsolatedAsyncioTestCase):
    def _make_impl(self) -> OpenAIAssistantImplementation:
        impl = OpenAIAssistantImplementation(
            api_key="test-key",
            max_retries=1,
            retry_max_wait=0.0,
        )
        impl.thread_id = "thread-1"
        impl.client = MagicMock()
        impl.client.responses = MagicMock()
        return impl

    async def test_omits_instructions_when_unset(self) -> None:
        impl = self._make_impl()
        captured_kwargs: dict = {}

        async def _create(**kwargs):
            captured_kwargs.update(kwargs)
            return _make_response()

        impl.client.responses.create = AsyncMock(side_effect=_create)

        await impl.submit_message_to_assistant("hello", "thread-1")
        self.assertNotIn("instructions", captured_kwargs)

    async def test_includes_instructions_when_set(self) -> None:
        impl = self._make_impl()
        impl.system_instructions = "Use concise answers."
        captured_kwargs: dict = {}

        async def _create(**kwargs):
            captured_kwargs.update(kwargs)
            return _make_response()

        impl.client.responses.create = AsyncMock(side_effect=_create)

        await impl.submit_message_to_assistant("hello", "thread-1")
        self.assertEqual(captured_kwargs.get("instructions"), "Use concise answers.")

    async def test_retries_transient_error_and_history_has_no_duplicate_user(self) -> None:
        impl = self._make_impl()
        impl.max_retries = 3

        rate_limit_exc = RateLimitError(
            message="rate limit",
            response=MagicMock(status_code=429, headers={}),
            body={"error": {"message": "rate limit"}},
        )
        impl.client.responses.create = AsyncMock(side_effect=[rate_limit_exc, _make_response()])

        await impl.submit_message_to_assistant("hello", "thread-1")

        self.assertEqual(impl.client.responses.create.call_count, 2)
        history = impl.history["thread-1"]
        user_messages = [m for m in history if m["role"] == "user" and m["content"] == "hello"]
        self.assertEqual(len(user_messages), 1)

    async def test_switches_to_explicit_fallback_after_rate_limit(self) -> None:
        impl = self._make_impl()
        impl.fallback_model = "gpt-4o-mini"

        rate_limit_exc = RateLimitError(
            message="rate limit",
            response=MagicMock(status_code=429, headers={}),
            body={"error": {"message": "rate limit"}},
        )
        impl.client.responses.create = AsyncMock(side_effect=[rate_limit_exc, _make_response()])

        await impl.submit_message_to_assistant("hello", "thread-1")

        self.assertEqual(impl.client.responses.create.call_count, 2)
        self.assertEqual(impl.client.responses.create.call_args_list[0].kwargs["model"], "gpt-4o")
        self.assertEqual(impl.client.responses.create.call_args_list[1].kwargs["model"], "gpt-4o-mini")
        self.assertTrue(impl.is_on_fallback_model)


if __name__ == "__main__":
    unittest.main()
