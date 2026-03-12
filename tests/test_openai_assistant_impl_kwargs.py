import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock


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


if __name__ == "__main__":
    unittest.main()
