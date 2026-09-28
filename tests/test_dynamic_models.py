import os
import asyncio
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from gta import AssistantAPIClient, ChatAPIClient
from gta.capabilities import ModelCapabilities, get_model_capabilities, list_available_models, list_registered_model_capabilities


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
            selected = available["kisski"][0]["name"]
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
            listing.return_value = {
                "openai": [{"name": "new-model", "capabilities": {}}],
                "google": [],
                "kisski": [{"name": "new-model", "capabilities": {}}],
            }
            caps = await list_registered_model_capabilities(prefer_live=False)
        self.assertEqual([(c.model_name, c.provider) for c in caps.models], [
            ("new-model", "openai"), ("new-model", "kisski")
        ])
        self.assertEqual([c.source for c in caps.models], ["unknown", "live"])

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

    async def test_capability_listing_reuses_one_kisski_availability_snapshot(self):
        sdk = MagicMock()
        sdk.models.list = AsyncMock(return_value=SimpleNamespace(data=[
            SimpleNamespace(id="qwen3.6-35b-a3b"),
            SimpleNamespace(id="future-one"),
            SimpleNamespace(id="future-two"),
        ]))
        sdk.close = AsyncMock()
        with (
            patch.dict(os.environ, {"KISSKI_API_KEY": "test-key"}, clear=True),
            patch("gta.capabilities.AsyncOpenAI", return_value=sdk),
        ):
            caps = await list_registered_model_capabilities(prefer_live=True)
        sdk.models.list.assert_awaited_once()
        sdk.close.assert_awaited_once()
        by_name = {cap.model_name: cap for cap in caps.models}
        self.assertEqual(by_name["qwen3.6-35b-a3b"].source, "static")
        for model in ("future-one", "future-two"):
            self.assertEqual(by_name[model].source, "live")
            self.assertIsNone(by_name[model].context_window_tokens)
            self.assertIsNone(by_name[model].supports_tools)

    async def test_google_capability_fetch_has_bounded_fanout(self):
        active = 0
        peak = 0

        async def fetch(model):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.001)
                return ModelCapabilities(model, "google", None, None, None, "live")
            finally:
                active -= 1

        models = [f"models/future-{n}" for n in range(19)]
        with (
            patch("gta.capabilities.list_available_models", new_callable=AsyncMock) as listing,
            patch("gta.capabilities._fetch_gemini_live_capabilities", side_effect=fetch),
        ):
            listing.return_value = {
                "openai": [],
                "google": [{"name": model, "capabilities": {}} for model in models],
                "kisski": [],
            }
            with tempfile.TemporaryDirectory() as directory:
                caps = await list_registered_model_capabilities(
                    max_concurrency=3,
                    cache_path=Path(directory) / "model_capabilities.json",
                )
        self.assertEqual([cap.model_name for cap in caps.models], models)
        self.assertEqual(peak, 3)
        self.assertEqual(active, 0)

    async def test_invalid_capability_fanout_limit_rejected_before_listing(self):
        with patch("gta.capabilities.list_available_models", new_callable=AsyncMock) as listing:
            for limit in (0, -1, True, 1.5):
                with self.subTest(limit=limit), self.assertRaises(ValueError):
                    await list_registered_model_capabilities(max_concurrency=limit)
            listing.assert_not_awaited()
