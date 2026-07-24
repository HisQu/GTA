import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch


project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from gta.capabilities import get_model_capabilities, list_available_models  # noqa: E402
from gta.model_definitions import resolve_model_api  # noqa: E402


class TestModelDefinitionAliases(unittest.TestCase):
    def test_gpt5_latest_points_to_newest_configured_model(self) -> None:
        resolved_name, provider = resolve_model_api("gpt5-latest")
        self.assertEqual(provider, "openai")
        self.assertEqual(resolved_name, "gpt-5.4")

    def test_new_gemini_alias_is_resolved(self) -> None:
        resolved_name, provider = resolve_model_api("gemini-3.1-flash-light")
        self.assertEqual(provider, "google")
        self.assertEqual(resolved_name, "models/gemini-3.1-flash-lite-preview")

    def test_kisski_alias_is_resolved(self) -> None:
        resolved_name, provider = resolve_model_api("kisski")
        self.assertEqual(provider, "kisski")
        self.assertEqual(resolved_name, "qwen3.6-35b-a3b")

    def test_current_kisski_model_is_resolved(self) -> None:
        resolved_name, provider = resolve_model_api("deepseek-v4-flash")
        self.assertEqual(provider, "kisski")
        self.assertEqual(resolved_name, "deepseek-v4-flash")

    def test_lmstudio_qwen_model_id_is_resolved(self) -> None:
        resolved_name, provider = resolve_model_api("qwen/qwen3.6-27b")
        self.assertEqual(provider, "kisski")
        self.assertEqual(resolved_name, "qwen/qwen3.6-27b")

    def test_gpt_oss_alias_resolves_to_live_kisski_id(self) -> None:
        resolved_name, provider = resolve_model_api("gpt-oss-120b")
        self.assertEqual(provider, "kisski")
        self.assertEqual(resolved_name, "openai-gpt-oss-120b")


class TestCapabilitiesFallback(unittest.IsolatedAsyncioTestCase):
    async def test_gemini_25_pro_static_limit_is_not_two_million(self) -> None:
        env = dict(os.environ)
        env.pop("GOOGLE_API_KEY", None)
        with patch.dict(os.environ, env, clear=True):
            caps = await get_model_capabilities("gemini-2.5-pro", prefer_live=True)
        self.assertEqual(caps.model_name, "models/gemini-2.5-pro")
        self.assertEqual(caps.context_window_tokens, 1_048_576)
        self.assertEqual(caps.max_output_tokens, 65_536)

    async def test_list_available_models_uses_gemini_generation_filter(self) -> None:
        fake_model_good = MagicMock()
        fake_model_good.name = "models/gemini-3.1-pro-preview"
        fake_model_good.supported_generation_methods = [
            "generateContent",
            "countTokens",
        ]

        fake_model_skip = MagicMock()
        fake_model_skip.name = "models/not-generative"
        fake_model_skip.supported_generation_methods = ["embedContent"]

        fake_client = MagicMock()
        fake_client.models.list.return_value = [fake_model_good, fake_model_skip]

        with (
            patch.dict(os.environ, {"GOOGLE_API_KEY": "x"}, clear=False),
            patch("gta.capabilities.genai.Client", return_value=fake_client),
        ):
            result = await list_available_models(provider="google")

        self.assertEqual(result["google"], ["models/gemini-3.1-pro-preview"])

    async def test_list_available_models_openai_filters_chat_like_ids(self) -> None:
        fake_list_response = MagicMock()
        fake_list_response.data = [
            MagicMock(id="gpt-5.4"),
            MagicMock(id="o3-mini"),
            MagicMock(id="text-embedding-3-large"),
        ]

        fake_openai_client = MagicMock()
        fake_openai_client.models.list = AsyncMock(return_value=fake_list_response)
        fake_openai_client.close = AsyncMock()

        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "x"}, clear=False),
            patch("gta.capabilities.AsyncOpenAI", return_value=fake_openai_client),
        ):
            result = await list_available_models(provider="openai")

        self.assertEqual(result["openai"], ["gpt-5.4", "o3-mini"])
        fake_openai_client.close.assert_awaited_once()

    async def test_kisski_alias_uses_gta_static_capabilities(self) -> None:
        env = dict(os.environ)
        env.pop("KISSKI_API_KEY", None)
        with patch.dict(os.environ, env, clear=True):
            caps = await get_model_capabilities("kisski", prefer_live=True)

        self.assertEqual(caps.model_name, "qwen3.6-35b-a3b")
        self.assertEqual(caps.provider, "kisski")
        self.assertEqual(caps.context_window_tokens, 262_144)
        self.assertEqual(caps.max_output_tokens, 65_536)
        self.assertEqual(caps.source, "static")

    async def test_kisski_static_capabilities_are_gta_owned(self) -> None:
        caps = await get_model_capabilities("qwen3-coder-next", prefer_live=False)

        self.assertEqual(caps.provider, "kisski")
        self.assertEqual(caps.context_window_tokens, 262_144)
        self.assertEqual(caps.max_output_tokens, 65_536)
        self.assertEqual(caps.source, "static")

    async def test_kisski_registered_models_have_gta_static_capability_fallback(
        self,
    ) -> None:
        caps = await get_model_capabilities("qwen3.5-397b-a17b", prefer_live=False)

        self.assertEqual(caps.provider, "kisski")
        self.assertEqual(caps.context_window_tokens, 262_144)
        self.assertEqual(caps.max_output_tokens, 81_920)
        self.assertEqual(caps.supports_tools, False)
        self.assertEqual(caps.source, "static")

    async def test_lmstudio_qwen_uses_qwen36_static_limits(self) -> None:
        caps = await get_model_capabilities(
            "qwen/qwen3.6-27b",
            prefer_live=False,
        )

        self.assertEqual(caps.provider, "kisski")
        self.assertEqual(caps.context_window_tokens, 262_144)
        self.assertEqual(caps.max_output_tokens, 65_536)
        self.assertEqual(caps.supports_tools, False)
        self.assertEqual(caps.source, "static")

    async def test_kisski_static_capabilities_are_model_specific(self) -> None:
        expected = {
            "gpt-oss-120b": (128_000, 65_536),
            "glm-4.7": (200_000, 128_000),
            "medgemma-27b-it": (128_000, 8_192),
            "mistral-medium-3.5-128b": (262_144, 65_536),
            "qwen3.5-397b-a17b": (262_144, 81_920),
        }
        for model_name, (context_window, max_output) in expected.items():
            with self.subTest(model_name=model_name):
                caps = await get_model_capabilities(model_name, prefer_live=False)
                self.assertEqual(caps.provider, "kisski")
                self.assertEqual(caps.context_window_tokens, context_window)
                self.assertEqual(caps.max_output_tokens, max_output)
                self.assertEqual(caps.supports_tools, False)
                self.assertEqual(caps.source, "static")

    async def test_kisski_live_availability_uses_static_limits(self) -> None:
        fake_list_response = MagicMock()
        fake_list_response.data = [MagicMock(id="qwen3.5-397b-a17b")]
        fake_kisski_client = MagicMock()
        fake_kisski_client.models.list = AsyncMock(return_value=fake_list_response)
        fake_kisski_client.close = AsyncMock()

        with (
            patch.dict(os.environ, {"KISSKI_API_KEY": "x"}, clear=False),
            patch("gta.capabilities.AsyncOpenAI", return_value=fake_kisski_client),
        ):
            caps = await get_model_capabilities("qwen3.5-397b-a17b", prefer_live=True)

        self.assertEqual(caps.provider, "kisski")
        self.assertEqual(caps.context_window_tokens, 262_144)
        self.assertEqual(caps.max_output_tokens, 81_920)
        self.assertEqual(caps.supports_tools, False)
        self.assertEqual(caps.source, "static")

    async def test_list_available_models_kisski_uses_openai_compatible_models_endpoint(
        self,
    ) -> None:
        fake_list_response = MagicMock()
        fake_list_response.data = [
            MagicMock(id="meta-llama-3.1-8b-instruct"),
            MagicMock(id="qwen2.5-coder-32b-instruct"),
        ]

        fake_kisski_client = MagicMock()
        fake_kisski_client.models.list = AsyncMock(return_value=fake_list_response)
        fake_kisski_client.close = AsyncMock()

        with (
            patch.dict(os.environ, {"KISSKI_API_KEY": "x"}, clear=False),
            patch(
                "gta.capabilities.AsyncOpenAI", return_value=fake_kisski_client
            ) as openai_ctor,
        ):
            result = await list_available_models(provider="kisski")

        self.assertEqual(
            result["kisski"],
            ["meta-llama-3.1-8b-instruct", "qwen2.5-coder-32b-instruct"],
        )
        openai_ctor.assert_called_once()
        self.assertEqual(
            str(openai_ctor.call_args.kwargs["base_url"]),
            "https://chat-ai.academiccloud.de/v1",
        )
        fake_kisski_client.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
