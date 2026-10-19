"""Capability flags and the detailed listing ported from #24 onto #25's catalogue API."""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from gta.capabilities import (
    get_static_model_capabilities,
    list_available_model_details,
)
from gta.completion import Credentials
from gta.model_filter import model_modalities


async def _models(ids: list[str]):
    for model_id in ids:
        yield MagicMock(id=model_id)


class ModelModalityTests(unittest.TestCase):
    def test_known_non_chat_families_are_false_and_unknown_ids_stay_none(self) -> None:
        self.assertFalse(model_modalities("text-embedding-3-large", "openai").supports_chat)
        realtime = model_modalities("gpt-realtime", "openai")
        self.assertFalse(realtime.supports_chat)
        self.assertTrue(realtime.supports_audio)
        image = model_modalities("models/gemini-3-pro-image-preview", "google")
        self.assertTrue(image.supports_image_generation)
        self.assertIsNone(model_modalities("future-model", "kisski").supports_chat)

    def test_gemini_generate_content_metadata_confirms_chat(self) -> None:
        self.assertTrue(model_modalities(
            "models/gemini-2.5-pro", "google", supported_actions=["generateContent"],
        ).supports_chat)
        self.assertFalse(model_modalities(
            "models/gemini-2.5-pro", "google", supported_actions=["embedContent"],
        ).supports_chat)

    def test_gta_table_models_are_supported_text_models(self) -> None:
        known = get_static_model_capabilities("gpt-5.4", provider="openai")
        self.assertTrue(known.supports_chat)
        self.assertTrue(known.gta_supported)
        unknown = get_static_model_capabilities("gpt-9-future", provider="openai")
        self.assertIsNone(unknown.supports_chat)
        self.assertIsNone(unknown.gta_supported)


class ModelDetailsListingTests(unittest.IsolatedAsyncioTestCase):
    async def test_details_keep_every_listed_model_with_its_capabilities(self) -> None:
        client = MagicMock()
        client.models.list.return_value = _models(["text-embedding-3-large", "gpt-5.4"])
        client.close = AsyncMock()
        with patch("gta.capabilities.AsyncOpenAI", return_value=client):
            details = await list_available_model_details(
                "openai", credentials_by_provider={"openai": Credentials(api_key="k")},
            )
        by_name = {entry["name"]: entry["capabilities"] for entry in details["openai"]}
        self.assertEqual(sorted(by_name), ["gpt-5.4", "text-embedding-3-large"])
        self.assertFalse(by_name["text-embedding-3-large"]["supports_chat"])
        self.assertTrue(by_name["gpt-5.4"]["gta_supported"])
        self.assertEqual(by_name["gpt-5.4"]["context_window_tokens"], 400_000)
        client.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
