"""Profile settings, package ownership and isolated child environment."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from gta.completion.errors import InvalidRequestError, UnavailableError
from gta.completion.local import CodexLocalAdapter, CodexProbePolicy
from gta.completion.local.codex.profile import native_executable, validate_profile
from gta.completion.local.codex.session import RestrictedCodexSession
from tests.support.codex import completion_request as request


@pytest.mark.parametrize("config", [
    'model_provider="custom"', '[mcp_servers.fixture]\ncommand="forbidden"',
    '[features]\nshell_tool=true', 'notify=["forbidden"]',
    'forced_login_method="api"', 'model_verbosity="unrecognized"',
])
@pytest.mark.asyncio
async def test_unsafe_config_is_rejected_without_spawn_or_rewrite(codex_profile, config):
    path = codex_profile.state_home / "config.toml"
    path.write_text(config, encoding="utf-8")
    before = path.read_bytes()

    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as spawn:
        with pytest.raises(InvalidRequestError):
            await CodexLocalAdapter(codex_profile).complete(request(), None)
    spawn.assert_not_awaited()
    assert path.read_bytes() == before


def test_harmless_login_model_and_output_settings_are_allowed(codex_profile, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(codex_profile.state_home))
    (codex_profile.state_home / "config.toml").write_text(
        'forced_login_method="chatgpt"\nmodel="some-model"\nmodel_reasoning_effort="high"\n'
        'model_verbosity="low"\n', encoding="utf-8",
    )
    assert validate_profile(codex_profile) == codex_profile.state_home


def test_native_generated_state_allows_repeated_profile_validation(codex_profile):
    (codex_profile.state_home / "skills/.system").mkdir(parents=True)
    (codex_profile.state_home / "skills/.system/openai-docs").mkdir()
    for name in ("tmp", "state_5.sqlite", "installation_id", ".sandbox_migration"):
        (codex_profile.state_home / name).touch()
    assert validate_profile(codex_profile) == codex_profile.state_home
    assert validate_profile(codex_profile) == codex_profile.state_home


@pytest.mark.parametrize("repository", ["malformed", None, {}])
def test_malformed_package_metadata_is_typed_unavailable(codex_profile, repository):
    path = codex_profile.native_executable.parents[3] / "package.json"
    metadata = json.loads(path.read_text())
    metadata["repository"] = repository
    path.write_text(json.dumps(metadata))
    with pytest.raises(UnavailableError):
        native_executable(codex_profile)


def test_stock_home_and_extensions_are_rejected(codex_profile):
    with patch.object(Path, "home", return_value=codex_profile.state_home.parent):
        stock = codex_profile.state_home.parent / ".codex"
        stock.mkdir()
        from gta.completion.local import CodexLocalProfile

        with pytest.raises(InvalidRequestError):
            validate_profile(CodexLocalProfile(stock))
    (codex_profile.state_home / "skills/user").mkdir(parents=True)
    with pytest.raises(InvalidRequestError):
        validate_profile(codex_profile)


@pytest.mark.asyncio
async def test_temporary_cleanup_error_is_false_not_raw_oserror(codex_profile, tmp_path):
    session = RestrictedCodexSession(codex_profile, CodexProbePolicy())
    session.root = tmp_path / "isolated"
    session.root.mkdir()
    with patch("gta.completion.local.codex.session.shutil.rmtree", side_effect=PermissionError):
        assert await session.close() is False
