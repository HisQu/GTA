import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from gta import AssistantAPIClient, ChatAPIClient
from gta.capabilities import get_model_capabilities, list_available_models, list_registered_model_capabilities


class TestDynamicModels(unittest.IsolatedAsyncioTestCase):
    async def test_listed_kisski_model_reaches_chat_and_assistant_requests(self):
        model = "new-vendor/model-not-in-static-metadata"
        sdk = MagicMock()
        sdk.models.list = AsyncMock(
            return_value=SimpleNamespace(data=[SimpleNamespace(id=model)])
        )
        sdk.chat.completions.create = AsyncMock(return_value=SimpleNamespace(
            id="response-1", model=model,
            choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))],
        ))
        sdk.close = AsyncMock()
        with (
            patch.dict(os.environ, {"KISSKI_API_KEY": "test-key"}, clear=True),
            patch("gta.capabilities.AsyncOpenAI", return_value=sdk),
            patch("gta.ChatAPI.openai_chat_impl.AsyncOpenAI", return_value=sdk),
            patch("gta.AssistantAPI.kisski_assistant_impl.AsyncOpenAI", return_value=sdk),
            patch("gta.ChatAPI.chat_api.load_dotenv"),
        ):
            available = await list_available_models(provider="kisski")
            selected = available["kisski"][0]
            async with ChatAPIClient(model=selected, provider="kisski") as chat:
                self.assertEqual(await chat.send_message("Hi"), "hello")
                self.assertEqual(sdk.chat.completions.create.call_args.kwargs["model"], model)
                sdk.chat.completions.create.side_effect = ValueError("model unavailable")
                with self.assertRaisesRegex(ValueError, "model unavailable"):
                    await chat.send_message("Hi again")
                sdk.chat.completions.create.side_effect = None

            assistant = AssistantAPIClient(model_name_for_creation=selected, provider="kisski")
            try:
                await assistant.init_assistant(name="Test", instructions="Be brief")
                await assistant.start_run("Hi")
                self.assertEqual(sdk.chat.completions.create.call_args.kwargs["model"], model)
                await assistant.cleanup_client()
                assistant = AssistantAPIClient(model_name_for_creation=selected, provider="kisski")
                await assistant.init_assistant(
                    name="Test", instructions="Be brief", model_override="another-new-model"
                )
                await assistant.start_run("Hi")
                self.assertEqual(
                    sdk.chat.completions.create.call_args.kwargs["model"], "another-new-model"
                )
                caps = await assistant.get_model_capabilities(prefer_live=False)
                self.assertEqual(caps.model_name, "another-new-model")
                self.assertEqual(caps.source, "unknown")
            finally:
                await assistant.cleanup_client()

    async def test_capability_list_preserves_provider_for_shared_raw_id(self):
        with patch("gta.capabilities.list_available_models", new_callable=AsyncMock) as listing:
            listing.return_value = {"openai": ["new-model"], "google": [], "kisski": ["new-model"]}
            caps = await list_registered_model_capabilities(prefer_live=False)
        self.assertEqual([(c.model_name, c.provider) for c in caps], [
            ("new-model", "openai"), ("new-model", "kisski")
        ])
        self.assertTrue(all(c.source == "unknown" for c in caps))

    async def test_static_capabilities_do_not_cross_provider_boundary(self):
        openai = await get_model_capabilities("gpt-4o", provider="openai", prefer_live=False)
        kisski = await get_model_capabilities("gpt-4o", provider="kisski", prefer_live=False)
        self.assertEqual(openai.source, "static")
        self.assertEqual(kisski.source, "unknown")
        self.assertIsNone(kisski.context_window_tokens)
        self.assertIsNone(kisski.supports_tools)

    async def test_new_kisski_model_has_unknown_tool_support_when_listed_live(self):
        model = "new-kisski-model"
        sdk = MagicMock()
        sdk.models.list = AsyncMock(return_value=SimpleNamespace(data=[SimpleNamespace(id=model)]))
        sdk.close = AsyncMock()
        with (
            patch("gta.capabilities.get_kisski_api_key", return_value="test-key"),
            patch("gta.capabilities.AsyncOpenAI", return_value=sdk),
        ):
            caps = await get_model_capabilities(model, provider="kisski", prefer_live=True)
        self.assertEqual(caps.source, "live")
        self.assertIsNone(caps.context_window_tokens)
        self.assertIsNone(caps.max_output_tokens)
        self.assertIsNone(caps.supports_tools)
