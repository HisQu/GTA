"""Unsupported-platform rejection remains active on every test platform."""

from unittest.mock import AsyncMock, patch

import pytest

from gta.completion import CompletionRequest, Message
from gta.completion.errors import UnavailableError
from gta.completion.local import GeminiLocalAdapter, GeminiLocalProfile


@pytest.mark.asyncio
@pytest.mark.parametrize("system,machine", [("Linux", "x86_64"), ("Darwin", "arm64"), ("Windows", "arm64")])
async def test_unsupported_native_platform_rejected_before_bundle_or_spawn(tmp_path, monkeypatch, system, machine):
    monkeypatch.setattr("gta.completion.local.gemini.profile.platform.system", lambda: system)
    monkeypatch.setattr("gta.completion.local.gemini.profile.platform.machine", lambda: machine)
    profile = GeminiLocalProfile(tmp_path, tmp_path / "package/bundle/gemini.js", tmp_path / "node")
    value = CompletionRequest(provider="google", connection_mode="local", model="native-model",
                              messages=(Message(role="user", content="private material"),))
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as spawn, patch(
        "gta.completion.local.gemini.session.verify_bundle",
    ) as verify:
        with pytest.raises(UnavailableError):
            await GeminiLocalAdapter(profile).complete(value, None)
    spawn.assert_not_awaited()
    verify.assert_not_called()
