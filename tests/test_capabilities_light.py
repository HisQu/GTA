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
        fake_model_good.supported_generation_methods = ["generateContent", "countTokens"]

        fake_model_skip = MagicMock()
        fake_model_skip.name = "models/not-generative"
        fake_model_skip.supported_generation_methods = ["embedContent"]

        fake_client = MagicMock()
        fake_client.models.list.return_value = [fake_model_good, fake_model_skip]

        with patch.dict(os.environ, {"GOOGLE_API_KEY": "x"}, clear=False), patch(
            "gta.capabilities.genai.Client", return_value=fake_client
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

        with patch.dict(os.environ, {"OPENAI_API_KEY": "x"}, clear=False), patch(
            "gta.capabilities.AsyncOpenAI", return_value=fake_openai_client
        ):
            result = await list_available_models(provider="openai")

        self.assertEqual(result["openai"], ["gpt-5.4", "o3-mini"])
        fake_openai_client.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
