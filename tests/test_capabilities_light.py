import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from gta.capabilities import get_model_capabilities, list_available_models  # noqa: E402
from gta.model_definitions import resolve_model_api  # noqa: E402


def _async_models(items):
    async def generate():
        for item in items:
            yield item
    return generate()


class TestRawModelResolution(unittest.TestCase):
    def test_unknown_raw_model_is_preserved_for_each_provider(self):
        for provider in ("openai", "google", "kisski"):
            self.assertEqual(resolve_model_api("new-model/id", provider), ("new-model/id", provider))

    def test_invalid_provider_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_model_api("new-model", "invalid")


class TestCapabilitiesFallback(unittest.IsolatedAsyncioTestCase):
    async def test_google_generate_content_does_not_imply_tool_support(self) -> None:
        fake_model = MagicMock()
        fake_model.input_token_limit = 1000
        fake_model.output_token_limit = 100
        fake_model.supported_actions = ["generateContent"]
        fake_client = MagicMock()
        fake_client.aio.models.get = AsyncMock(return_value=fake_model)
        fake_client.aio.aclose = AsyncMock()
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "x"}, clear=False), patch(
            "gta.capabilities.genai.Client", return_value=fake_client
        ):
            caps = await get_model_capabilities("models/future", provider="google")
        self.assertEqual(caps.source, "live")
        self.assertIsNone(caps.supports_tools)
        fake_client.aio.aclose.assert_awaited_once()
        fake_client.close.assert_called_once()

    async def test_google_capability_lookup_closes_client_after_sdk_error(self) -> None:
        fake_client = MagicMock()
        fake_client.aio.models.get = AsyncMock(side_effect=RuntimeError("SDK error"))
        fake_client.aio.aclose = AsyncMock()
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "x"}, clear=False), patch(
            "gta.capabilities.genai.Client", return_value=fake_client
        ):
            caps = await get_model_capabilities("models/future", provider="google")
        self.assertEqual(caps.source, "unknown")
        fake_client.aio.aclose.assert_awaited_once()
        fake_client.close.assert_called_once()

    async def test_gemini_25_pro_static_limit_is_not_two_million(self) -> None:
        env = dict(os.environ)
        env.pop("GOOGLE_API_KEY", None)
        with patch.dict(os.environ, env, clear=True):
            caps = await get_model_capabilities("models/gemini-2.5-pro", provider="google", prefer_live=True)
        self.assertEqual(caps.model_name, "models/gemini-2.5-pro")
        self.assertEqual(caps.context_window_tokens, 1_048_576)
        self.assertEqual(caps.max_output_tokens, 65_536)

    async def test_list_available_models_preserves_google_model_ids(self) -> None:
        fake_model_good = MagicMock()
        fake_model_good.name = "models/gemini-3.1-pro-preview"
        fake_model_good.supported_generation_methods = ["generateContent", "countTokens"]

        fake_model_skip = MagicMock()
        fake_model_skip.name = "models/not-generative"
        fake_model_skip.supported_generation_methods = ["embedContent"]

        fake_client = MagicMock()
        fake_client.aio.models.list = AsyncMock(return_value=_async_models([fake_model_good, fake_model_skip]))
        fake_client.aio.aclose = AsyncMock()

        with patch.dict(os.environ, {"GOOGLE_API_KEY": "x"}, clear=False), patch(
            "gta.capabilities.genai.Client", return_value=fake_client
        ):
            result = await list_available_models(provider="google")

        self.assertEqual(result["google"], ["models/gemini-3.1-pro-preview", "models/not-generative"])
        fake_client.close.assert_called_once()

    async def test_google_listing_closes_client_after_sdk_error(self) -> None:
        fake_client = MagicMock()
        fake_client.aio.models.list = AsyncMock(side_effect=RuntimeError("SDK error"))
        fake_client.aio.aclose = AsyncMock()
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "x"}, clear=False), patch(
            "gta.capabilities.genai.Client", return_value=fake_client
        ):
            with self.assertRaisesRegex(RuntimeError, "SDK error"):
                await list_available_models(provider="google")
        fake_client.close.assert_called_once()

    async def test_list_available_models_preserves_openai_model_ids(self) -> None:
        fake_list_response = MagicMock()
        fake_list_response.data = [
            MagicMock(id="gpt-5.4"),
            MagicMock(id="o3-mini"),
            MagicMock(id="text-embedding-3-large"),
            MagicMock(id="future-model/alpha"),
        ]

        fake_openai_client = MagicMock()
        fake_openai_client.models.list.return_value = _async_models(fake_list_response.data)
        fake_openai_client.close = AsyncMock()

        with patch.dict(os.environ, {"OPENAI_API_KEY": "x"}, clear=False), patch(
            "gta.capabilities.AsyncOpenAI", return_value=fake_openai_client
        ):
            result = await list_available_models(provider="openai")

        self.assertEqual(result["openai"], ["future-model/alpha", "gpt-5.4", "o3-mini", "text-embedding-3-large"])
        fake_openai_client.close.assert_awaited_once()

    async def test_kisski_alias_uses_gta_static_capabilities(self) -> None:
        env = dict(os.environ)
        env.pop("KISSKI_API_KEY", None)
        with patch.dict(os.environ, env, clear=True):
            caps = await get_model_capabilities("qwen3.6-35b-a3b", provider="kisski", prefer_live=True)

        self.assertEqual(caps.model_name, "qwen3.6-35b-a3b")
        self.assertEqual(caps.provider, "kisski")
        self.assertEqual(caps.context_window_tokens, 262_144)
        self.assertEqual(caps.max_output_tokens, 65_536)
        self.assertEqual(caps.source, "static")

    async def test_kisski_static_capabilities_are_gta_owned(self) -> None:
        caps = await get_model_capabilities("qwen3-coder-next", provider="kisski", prefer_live=False)

        self.assertEqual(caps.provider, "kisski")
        self.assertEqual(caps.context_window_tokens, 262_144)
        self.assertEqual(caps.max_output_tokens, 65_536)
        self.assertEqual(caps.source, "static")

    async def test_kisski_registered_models_have_gta_static_capability_fallback(self) -> None:
        caps = await get_model_capabilities("qwen3.5-397b-a17b", provider="kisski", prefer_live=False)

        self.assertEqual(caps.provider, "kisski")
        self.assertEqual(caps.context_window_tokens, 262_144)
        self.assertEqual(caps.max_output_tokens, 81_920)
        self.assertEqual(caps.supports_tools, False)
        self.assertEqual(caps.source, "static")

    async def test_kisski_static_capabilities_are_model_specific(self) -> None:
        expected = {
            "openai-gpt-oss-120b": (128_000, 65_536),
            "glm-4.7": (200_000, 128_000),
            "medgemma-27b-it": (128_000, 8_192),
            "mistral-medium-3.5-128b": (262_144, 65_536),
            "qwen3.5-397b-a17b": (262_144, 81_920),
        }
        for model_name, (context_window, max_output) in expected.items():
            with self.subTest(model_name=model_name):
                caps = await get_model_capabilities(model_name, provider="kisski", prefer_live=False)
                self.assertEqual(caps.provider, "kisski")
                self.assertEqual(caps.context_window_tokens, context_window)
                self.assertEqual(caps.max_output_tokens, max_output)
                self.assertEqual(caps.supports_tools, False)
                self.assertEqual(caps.source, "static")

    async def test_kisski_live_availability_uses_static_limits(self) -> None:
        fake_list_response = MagicMock()
        fake_list_response.data = [MagicMock(id="qwen3.5-397b-a17b")]
        fake_kisski_client = MagicMock()
        fake_kisski_client.models.list.return_value = _async_models(fake_list_response.data)
        fake_kisski_client.close = AsyncMock()

        with patch.dict(os.environ, {"KISSKI_API_KEY": "x"}, clear=False), patch(
            "gta.capabilities.AsyncOpenAI", return_value=fake_kisski_client
        ):
            caps = await get_model_capabilities("qwen3.5-397b-a17b", provider="kisski", prefer_live=True)

        self.assertEqual(caps.provider, "kisski")
        self.assertEqual(caps.context_window_tokens, 262_144)
        self.assertEqual(caps.max_output_tokens, 81_920)
        self.assertEqual(caps.supports_tools, False)
        self.assertEqual(caps.source, "static")

    async def test_list_available_models_kisski_uses_openai_compatible_models_endpoint(self) -> None:
        fake_list_response = MagicMock()
        fake_list_response.data = [
            MagicMock(id="meta-llama-3.1-8b-instruct"),
            MagicMock(id="qwen2.5-coder-32b-instruct"),
        ]

        fake_kisski_client = MagicMock()
        fake_kisski_client.models.list.return_value = _async_models(fake_list_response.data)
        fake_kisski_client.close = AsyncMock()

        with patch.dict(os.environ, {"KISSKI_API_KEY": "x"}, clear=False), patch(
            "gta.capabilities.AsyncOpenAI", return_value=fake_kisski_client
        ) as openai_ctor:
            result = await list_available_models(provider="kisski")

        self.assertEqual(result["kisski"], ["meta-llama-3.1-8b-instruct", "qwen2.5-coder-32b-instruct"])
        openai_ctor.assert_called_once()
        self.assertEqual(str(openai_ctor.call_args.kwargs["base_url"]), "https://chat-ai.academiccloud.de/v1")
        fake_kisski_client.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
