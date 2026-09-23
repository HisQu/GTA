"""Opt-in catalog filtering keeps raw discovery and future model IDs intact."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gta.capabilities import list_available_models, list_registered_model_capabilities
from gta.completion import Credentials
from gta.model_filter import is_text_generation_candidate


class AsyncItems:
    def __init__(self, items):
        self.items = items

    def __aiter__(self):
        async def generate():
            for item in self.items:
                yield item
        return generate()


@pytest.mark.parametrize("model", [
    "o3-mini", "o4-mini", "gpt-4o", "gpt-5.4", "future-model/alpha",
    "ft:gpt-4o:org:audio-image-experiment:abc",
])
def test_openai_text_candidates(model):
    assert is_text_generation_candidate(model, "openai")


@pytest.mark.parametrize("model", [
    "text-embedding-3-large", "omni-moderation-latest", "tts-1", "whisper-1",
    "sora-2", "dall-e-3", "gpt-image-1", "o4-mini-deep-research",
    "gpt-4o-mini-transcribe", "gpt-4o-audio-preview", "gpt-realtime",
    "computer-use-preview", "gpt-3.5-turbo-instruct", "davinci-002",
    "code-davinci-002", "text-search-ada-doc-001",
    "ft:gpt-4o-audio-preview:org:ordinary-label:abc",
])
def test_openai_specialist_models_are_excluded(model):
    assert not is_text_generation_candidate(model, "openai")


def test_provider_boundaries_and_google_actions():
    assert is_text_generation_candidate("qwen3-omni-30b-a3b-instruct", "kisski")
    assert is_text_generation_candidate("org/future-text-model", "kisski")
    assert not is_text_generation_candidate("BAAI/bge-large-en-v1.5", "kisski")
    assert not is_text_generation_candidate("intfloat/e5-large-v2", "kisski")
    assert not is_text_generation_candidate("BAAI/bge-reranker-v2", "kisski")
    assert not is_text_generation_candidate("omni-moderation-latest", "kisski")
    assert is_text_generation_candidate("models/gemini-2.5-flash", "google", supported_actions=["generateContent"])
    assert is_text_generation_candidate("models/future", "google")
    assert not is_text_generation_candidate("models/future", "google", supported_actions=["embedContent"])
    assert not is_text_generation_candidate("models/future", "google", supported_actions=["notgenerateContent"])
    assert not is_text_generation_candidate("models/gemini-3-pro-image-preview", "google", supported_actions=["generateContent"])


@pytest.mark.asyncio
async def test_opt_in_filter_applies_to_explicit_openai_and_kisski_without_extra_calls():
    clients = []

    def factory(**kwargs):
        client = MagicMock()
        client.models.list.return_value = AsyncItems([
            SimpleNamespace(id="o4-mini"), SimpleNamespace(id="text-embedding-3-large"),
            SimpleNamespace(id="BAAI/bge-large-en-v1.5"), SimpleNamespace(id="future-model/alpha"),
        ])
        client.close = AsyncMock()
        clients.append((kwargs, client))
        return client

    credentials = {
        "openai": Credentials(api_key="first"),
        "kisski": Credentials(api_key="second"),
    }
    with patch("gta.capabilities.AsyncOpenAI", side_effect=factory):
        raw = await list_available_models(credentials_by_provider=credentials)
        filtered = await list_available_models(
            credentials_by_provider=credentials, text_generation_only=True,
        )
        capabilities = await list_registered_model_capabilities(
            credentials_by_provider={"kisski": credentials["kisski"]},
            text_generation_only=True, prefer_live=False,
        )
    assert "text-embedding-3-large" in raw["openai"]
    assert filtered["openai"] == ["BAAI/bge-large-en-v1.5", "future-model/alpha", "o4-mini"]
    assert filtered["kisski"] == ["future-model/alpha", "o4-mini"]
    assert [(entry.provider, entry.model_name) for entry in capabilities] == [
        ("kisski", "future-model/alpha"),
        ("kisski", "o4-mini"),
    ]
    assert [entry[0]["api_key"] for entry in clients] == ["first", "second"] * 2 + ["second"]
    for _, client in clients:
        client.models.list.assert_called_once()
        client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_google_actions_filter_at_listing_without_per_model_get():
    client = MagicMock()
    client.aio.models.list = AsyncMock(return_value=AsyncItems([
        SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/future", supported_actions=None),
        SimpleNamespace(name="models/embedding-001", supported_actions=["embedContent"]),
        SimpleNamespace(name="models/other-embed", supported_actions=["embedContent"]),
        SimpleNamespace(name="models/gemini-3-pro-image-preview", supported_actions=["generateContent"]),
    ]))
    client.aio.aclose = AsyncMock()
    with patch("gta.capabilities.genai.Client", return_value=client):
        result = await list_available_models(
            credentials_by_provider={"google": Credentials(api_key="key")},
            text_generation_only=True,
        )
    assert result == {"google": ["models/future", "models/gemini-2.5-flash"]}
    client.aio.models.list.assert_awaited_once()
    client.aio.models.get.assert_not_called()
