import os
import sys
import unittest
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from openai import APITimeoutError

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from gta.AssistantAPI.assistant_api import AssistantAPIClient  # noqa: E402
from gta.AssistantAPI.kisski_assistant_impl import KisskiAssistantImplementation  # noqa: E402
from gta.ChatAPI.chat_api import ChatAPIClient  # noqa: E402
from gta.model_definitions import get_kisski_timeout_seconds  # noqa: E402
from gta.provider_errors import ProviderRequestTimeoutError  # noqa: E402


class _FakeKisskiImpl:
    def __init__(
        self,
        api_key: str,
        model_name: str,
        assistant_id: str | None = None,
        *,
        base_url: str,
        max_retries: int = 3,
        retry_max_wait: float = 60.0,
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.assistant_id = assistant_id
        self.base_url = base_url
        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait
        self.thread_id = None


class TestKisskiAssistantFacade(unittest.TestCase):
    def test_assistant_client_selects_kisski_impl(self) -> None:
        with (
            patch.dict(os.environ, {"KISSKI_API_KEY": "test-kisski-key"}, clear=False),
            patch("gta.AssistantAPI.assistant_api.KisskiAssistantImplementation", _FakeKisskiImpl),
        ):
            client = AssistantAPIClient(model_name_for_creation="kisski", max_retries=7, retry_max_wait=12.0)

        self.assertEqual(client.api_type, "kisski")
        self.assertEqual(client.resolved_model_name, "qwen3.6-35b-a3b")
        self.assertEqual(client.impl.api_key, "test-kisski-key")  # type: ignore[attr-defined]
        self.assertEqual(client.impl.base_url, "https://chat-ai.academiccloud.de/v1")  # type: ignore[attr-defined]
        self.assertEqual(client.impl.max_retries, 7)  # type: ignore[attr-defined]
        self.assertEqual(client.impl.retry_max_wait, 12.0)  # type: ignore[attr-defined]

    def test_assistant_client_accepts_haiu_env_aliases(self) -> None:
        env = {
            "HAIU_OPENAI_API_KEY": "test-haiu-key",
            "HAIU_OPENAI_BASE_URL": "https://haiu.example/v1",
        }
        with (
            patch.dict(os.environ, env, clear=True),
            patch("gta.AssistantAPI.assistant_api.KisskiAssistantImplementation", _FakeKisskiImpl),
        ):
            client = AssistantAPIClient(model_name_for_creation="kisski")

        self.assertEqual(client.impl.api_key, "test-haiu-key")  # type: ignore[attr-defined]
        self.assertEqual(client.impl.base_url, "https://haiu.example/v1")  # type: ignore[attr-defined]


class TestKisskiChatFacade(unittest.TestCase):
    def test_kisski_default_timeout_is_six_minutes(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_kisski_timeout_seconds(), 360.0)

    def test_chat_client_selects_kisski_openai_compatible_impl(self) -> None:
        with patch.dict(os.environ, {"KISSKI_API_KEY": "test-kisski-key"}, clear=False), patch(
            "gta.ChatAPI.openai_chat_impl.AsyncOpenAI"
        ) as openai_ctor:
            client = ChatAPIClient(model="kisski", max_retries=4, retry_max_wait=11.0)

        self.assertEqual(client.api_type, "kisski")
        self.assertEqual(client.model_name, "qwen3.6-35b-a3b")
        self.assertEqual(client.impl.model_name, "qwen3.6-35b-a3b")
        self.assertEqual(client.impl.max_retries, 4)
        self.assertEqual(client.impl.retry_max_wait, 11.0)
        self.assertEqual(openai_ctor.call_args.kwargs["api_key"], "test-kisski-key")
        self.assertEqual(str(openai_ctor.call_args.kwargs["base_url"]), "https://chat-ai.academiccloud.de/v1")
        self.assertEqual(openai_ctor.call_args.kwargs["max_retries"], 0)

    def test_chat_client_accepts_haiu_env_aliases(self) -> None:
        env = {
            "HAIU_OPENAI_API_KEY": "test-haiu-key",
            "HAIU_OPENAI_BASE_URL": "https://haiu.example/v1",
        }
        with patch.dict(os.environ, env, clear=True), patch(
            "gta.ChatAPI.openai_chat_impl.AsyncOpenAI"
        ) as openai_ctor:
            ChatAPIClient(model="kisski")

        self.assertEqual(openai_ctor.call_args.kwargs["api_key"], "test-haiu-key")
        self.assertEqual(str(openai_ctor.call_args.kwargs["base_url"]), "https://haiu.example/v1")
        self.assertEqual(openai_ctor.call_args.kwargs["max_retries"], 0)

    def test_chat_client_passes_kisski_generation_params(self) -> None:
        fake_response = MagicMock()
        fake_response.choices = [MagicMock(message=MagicMock(content="pong"))]
        fake_client = MagicMock()
        fake_client.chat.completions.create = AsyncMock(return_value=fake_response)
        fake_client.close = AsyncMock()
        env = {
            "KISSKI_API_KEY": "test-kisski-key",
            "KISSKI_TEMPERATURE": "0.2",
            "KISSKI_TOP_P": "0.9",
            "KISSKI_MAX_TOKENS": "1234",
        }

        with patch.dict(os.environ, env, clear=True), patch(
            "gta.ChatAPI.openai_chat_impl.AsyncOpenAI",
            return_value=fake_client,
        ):
            client = ChatAPIClient(model="kisski")
            asyncio.run(client.impl.send_message("ping"))

        call_kwargs = fake_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["temperature"], 0.2)
        self.assertEqual(call_kwargs["top_p"], 0.9)
        self.assertEqual(call_kwargs["max_tokens"], 1234)

    def test_chat_client_raises_structured_timeout_without_retrying(self) -> None:
        fake_client = MagicMock()
        fake_client.chat.completions.create = AsyncMock(
            side_effect=APITimeoutError(httpx.Request("POST", "https://example.test/v1/chat/completions"))
        )
        fake_client.close = AsyncMock()
        env = {
            "KISSKI_API_KEY": "test-kisski-key",
            "KISSKI_TIMEOUT_SECONDS": "12",
        }

        with patch.dict(os.environ, env, clear=True), patch(
            "gta.ChatAPI.openai_chat_impl.AsyncOpenAI",
            return_value=fake_client,
        ):
            client = ChatAPIClient(model="kisski")
            with self.assertRaises(ProviderRequestTimeoutError) as exc:
                asyncio.run(client.impl.send_message("ping"))

        self.assertEqual(exc.exception.provider, "KISSKI")
        self.assertEqual(exc.exception.model, "qwen3.6-35b-a3b")
        self.assertEqual(exc.exception.timeout_seconds, 12.0)
        fake_client.chat.completions.create.assert_awaited_once()


class TestKisskiAssistantImplementation(unittest.IsolatedAsyncioTestCase):
    async def test_submit_message_uses_chat_completions_and_records_history(self) -> None:
        fake_response = MagicMock()
        fake_response.id = "chatcmpl-1"
        fake_response.model = "meta-llama-3.1-8b-instruct"
        fake_response.usage = {"total_tokens": 9}
        fake_response.choices = [MagicMock(message=MagicMock(content="Bonjour"))]

        fake_client = MagicMock()
        fake_client.chat.completions.create = AsyncMock(return_value=fake_response)
        fake_client.close = AsyncMock()

        with patch("gta.AssistantAPI.kisski_assistant_impl.AsyncOpenAI", return_value=fake_client), patch(
            "gta.model_definitions.importlib.import_module",
            side_effect=ModuleNotFoundError("haiu"),
        ):
            impl = KisskiAssistantImplementation(
                api_key="key",
                model_name="meta-llama-3.1-8b-instruct",
                base_url="https://example.test/v1",
            )
            _, thread_id = await impl.create_assistant("Test", "Answer briefly.", impl.current_model_name)
            run = await impl.submit_message_to_assistant("Say hello in French.", thread_id)

        self.assertEqual(run.id, "chatcmpl-1")
        self.assertEqual(run.status, "completed")
        fake_client.chat.completions.create.assert_awaited_once()
        call_kwargs = fake_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "meta-llama-3.1-8b-instruct")
        self.assertEqual(
            call_kwargs["messages"],
            [
                {"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": "Say hello in French."},
            ],
        )
        self.assertEqual(call_kwargs["temperature"], 0.0)
        self.assertEqual([m["role"] for m in impl.history[thread_id]], ["user", "assistant"])

    async def test_submit_message_uses_kisski_generation_param_overrides(self) -> None:
        fake_response = MagicMock()
        fake_response.id = "chatcmpl-2"
        fake_response.model = "qwen3.5-397b-a17b"
        fake_response.usage = {"total_tokens": 9}
        fake_response.choices = [MagicMock(message=MagicMock(content="Bonjour"))]
        fake_client = MagicMock()
        fake_client.chat.completions.create = AsyncMock(return_value=fake_response)
        fake_client.close = AsyncMock()
        env = {
            "KISSKI_TEMPERATURE": "0.1",
            "KISSKI_TOP_P": "0.8",
            "KISSKI_MAX_TOKENS": "2048",
        }

        with patch.dict(os.environ, env, clear=True), patch(
            "gta.AssistantAPI.kisski_assistant_impl.AsyncOpenAI",
            return_value=fake_client,
        ):
            impl = KisskiAssistantImplementation(
                api_key="key",
                model_name="qwen3.5-397b-a17b",
                base_url="https://example.test/v1",
            )
            _, thread_id = await impl.create_assistant("Test", "Answer briefly.", impl.current_model_name)
            await impl.submit_message_to_assistant("Say hello in French.", thread_id)

        call_kwargs = fake_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["temperature"], 0.1)
        self.assertEqual(call_kwargs["top_p"], 0.8)
        self.assertEqual(call_kwargs["max_tokens"], 2048)

    async def test_submit_message_raises_structured_timeout_without_retrying(self) -> None:
        fake_client = MagicMock()
        fake_client.chat.completions.create = AsyncMock(
            side_effect=APITimeoutError(httpx.Request("POST", "https://example.test/v1/chat/completions"))
        )
        fake_client.close = AsyncMock()
        env = {"KISSKI_TIMEOUT_SECONDS": "12"}

        with patch.dict(os.environ, env, clear=True), patch(
            "gta.AssistantAPI.kisski_assistant_impl.AsyncOpenAI",
            return_value=fake_client,
        ):
            impl = KisskiAssistantImplementation(
                api_key="key",
                model_name="qwen3.5-397b-a17b",
                base_url="https://example.test/v1",
            )
            _, thread_id = await impl.create_assistant("Test", "Answer briefly.", impl.current_model_name)
            with self.assertRaises(ProviderRequestTimeoutError) as exc:
                await impl.submit_message_to_assistant("Say hello.", thread_id)

        self.assertEqual(exc.exception.provider, "KISSKI")
        self.assertEqual(exc.exception.model, "qwen3.5-397b-a17b")
        self.assertEqual(exc.exception.timeout_seconds, 12.0)
        fake_client.chat.completions.create.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
