"""Explicit connection discovery never falls back to ambient credentials."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gta.capabilities import (
    get_model_capabilities,
    get_static_model_capabilities,
    list_available_models,
    list_registered_model_capabilities,
)
from gta.completion import AuthenticationError, Credentials, InvalidRequestError


class AsyncItems:
    def __init__(self, items):
        self.items = items

    def __aiter__(self):
        async def generate():
            for item in self.items:
                yield item
        return generate()


@pytest.mark.asyncio
async def test_explicit_openai_and_kisski_keep_raw_ids_and_isolate_keys():
    clients = []

    def factory(**kwargs):
        client = MagicMock()
        client.models.list.return_value = AsyncItems([SimpleNamespace(id="shared/new-id")])
        client.close = AsyncMock()
        clients.append((kwargs, client))
        return client

    with (
        patch.dict(os.environ, {"OPENAI_API_KEY": "ambient", "KISSKI_API_KEY": "ambient"}),
        patch("gta.capabilities.AsyncOpenAI", side_effect=factory),
    ):
        available = await list_available_models(credentials_by_provider={
            "openai": Credentials(api_key="first"),
            "kisski": Credentials(api_key="second", base_url="https://kisski.test/v1"),
        })
    assert available == {"openai": ["shared/new-id"], "kisski": ["shared/new-id"]}
    assert [entry[0]["api_key"] for entry in clients] == ["first", "second"]
    assert clients[1][0]["base_url"] == "https://kisski.test/v1"
    for _, client in clients:
        client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_explicit_google_and_anthropic_clients_close():
    google = MagicMock()
    google.aio.models.list = AsyncMock(return_value=AsyncItems([SimpleNamespace(name="models/future")]))
    google.aio.aclose = AsyncMock()
    anthropic = MagicMock()
    anthropic.models.list.return_value = AsyncItems([SimpleNamespace(id="claude-future")])
    anthropic.close = AsyncMock()
    with (
        patch("gta.capabilities.genai.Client", return_value=google) as google_factory,
        patch("gta.capabilities.importlib.import_module", return_value=SimpleNamespace(AsyncAnthropic=MagicMock(return_value=anthropic))) as imported,
    ):
        available = await list_available_models(credentials_by_provider={
            "google": Credentials(api_key="google-key"),
            "anthropic": Credentials(api_key="anthropic-key"),
        })
    assert available == {"google": ["models/future"], "anthropic": ["claude-future"]}
    assert google_factory.call_args.kwargs["api_key"] == "google-key"
    imported.assert_called_once_with("anthropic")
    google.close.assert_called_once()
    google.aio.aclose.assert_awaited_once()
    anthropic.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_explicit_missing_credentials_never_use_environment():
    with patch.dict(os.environ, {"OPENAI_API_KEY": "ambient"}):
        with pytest.raises(AuthenticationError):
            await list_available_models(provider="openai", credentials_by_provider={})
        with pytest.raises(AuthenticationError):
            await list_available_models(credentials_by_provider={"openai": Credentials()})
    with patch("gta.capabilities.AsyncOpenAI") as constructor:
        constructor.return_value.models.list.return_value = AsyncItems([])
        constructor.return_value.close = AsyncMock()
        await list_available_models(credentials_by_provider={"kisski": Credentials(api_key="key")})
        assert constructor.call_args.kwargs["base_url"] == "https://chat-ai.academiccloud.de/v1"


@pytest.mark.asyncio
async def test_provider_scoped_metadata_and_availability_are_separate():
    model = "gpt-4o"
    with patch("gta.capabilities.AsyncOpenAI") as factory:
        client = factory.return_value
        client.models.list.return_value = AsyncItems([SimpleNamespace(id=model)])
        client.close = AsyncMock()
        entries = await list_registered_model_capabilities(
            credentials_by_provider={"kisski": Credentials(api_key="key", base_url="https://kisski.test/v1")},
            prefer_live=False,
        )
    assert len(entries) == 1
    assert (entries[0].provider, entries[0].model_name, entries[0].source) == ("kisski", model, "live")
    assert entries[0].supports_tools is None
    openai = await get_model_capabilities(model, provider="openai", prefer_live=False)
    assert openai.source == "static" and openai.supports_tools is True


@pytest.mark.asyncio
async def test_static_helper_matches_async_fallback_without_io():
    for provider in ("openai", "google", "kisski", "anthropic"):
        for model in ("gpt-4o", "future/model"):
            static = get_static_model_capabilities(model, provider=provider)
            async_fallback = await get_model_capabilities(
                model, provider=provider, prefer_live=False
            )
            assert static == async_fallback
    with pytest.raises(InvalidRequestError):
        get_static_model_capabilities("", provider="openai")


@pytest.mark.asyncio
async def test_sdk_failure_is_typed_and_does_not_echo_secret():
    client = MagicMock()
    client.models.list.side_effect = RuntimeError("secret-key")
    client.close = AsyncMock()
    with patch("gta.capabilities.AsyncOpenAI", return_value=client):
        with pytest.raises(InvalidRequestError) as caught:
            await list_available_models(credentials_by_provider={"openai": Credentials(api_key="secret-key")})
    assert "secret-key" not in str(caught.value)
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_openai_and_anthropic_iterate_all_async_pages():
    openai = MagicMock()
    openai.models.list.return_value = AsyncItems([
        SimpleNamespace(id="first"), SimpleNamespace(id="later/page")
    ])
    openai.close = AsyncMock()
    anthropic = MagicMock()
    anthropic.models.list.return_value = AsyncItems([
        SimpleNamespace(id="claude-first"), SimpleNamespace(id="claude-later")
    ])
    anthropic.close = AsyncMock()
    with (
        patch("gta.capabilities.AsyncOpenAI", return_value=openai),
        patch("gta.capabilities.importlib.import_module", return_value=SimpleNamespace(AsyncAnthropic=MagicMock(return_value=anthropic))),
    ):
        available = await list_available_models(credentials_by_provider={
            "openai": Credentials(api_key="one"),
            "anthropic": Credentials(api_key="two"),
        })
    assert available == {
        "openai": ["first", "later/page"],
        "anthropic": ["claude-first", "claude-later"],
    }
    openai.models.list.assert_called_once()
    anthropic.models.list.assert_called_once()


@pytest.mark.asyncio
async def test_cleanup_failure_preserves_primary_auth_and_cancellation():
    error = RuntimeError("private-key")
    error.status_code = 401
    client = MagicMock()
    client.models.list.side_effect = error
    client.close = AsyncMock(side_effect=RuntimeError("close-private-key"))
    with patch("gta.capabilities.AsyncOpenAI", return_value=client):
        with pytest.raises(AuthenticationError) as caught:
            await list_available_models(credentials_by_provider={"openai": Credentials(api_key="private-key")})
    assert "private-key" not in str(caught.value)

    client.models.list.side_effect = asyncio.CancelledError
    with patch("gta.capabilities.AsyncOpenAI", return_value=client):
        with pytest.raises(asyncio.CancelledError):
            await list_available_models(credentials_by_provider={"openai": Credentials(api_key="private-key")})


@pytest.mark.asyncio
async def test_constructor_and_cleanup_failures_are_sanitized():
    with patch("gta.capabilities.AsyncOpenAI", side_effect=RuntimeError("private-key")):
        with pytest.raises(Exception) as caught:
            await list_available_models(credentials_by_provider={"openai": Credentials(api_key="private-key")})
    assert "private-key" not in str(caught.value)

    client = MagicMock()
    client.models.list.return_value = AsyncItems([])
    client.close = AsyncMock(side_effect=RuntimeError("private-key"))
    with patch("gta.capabilities.AsyncOpenAI", return_value=client):
        with pytest.raises(Exception) as caught:
            await list_available_models(credentials_by_provider={"openai": Credentials(api_key="private-key")})
    assert "private-key" not in str(caught.value)
