"""Offline sign-in planning never authenticates or submits a model request."""

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from gta.completion.local.gemini import profile as gemini
from gta.completion.local.probe import CliProbePolicy
from gta.completion.local.setup import (
    LocalSignInBlocked,
    LocalSignInManual,
    LocalSignInPlan,
    plan_local_sign_in,
)


def forbid_auth_contents(monkeypatch, auth):
    open_file = Path.open

    def reject_auth_open(path, *args, **kwargs):
        assert path != auth
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reject_auth_open)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "google", "antigravity", "unknown"])
async def test_missing_profile_or_unsupported_provider_never_spawns(provider, monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr("gta.completion.local.setup._run_command", run)
    monkeypatch.setattr("gta.completion.local.codex.profile._run_command", run)
    result = await plan_local_sign_in(provider)
    assert result == LocalSignInBlocked(provider, "dedicated_profile_required"
                                       if provider in {"openai", "google"} else "unsupported_provider")
    run.assert_not_awaited()


@pytest.mark.asyncio
async def test_codex_exact_native_login_plan_probes_version_only(codex_profile, monkeypatch):
    policy = CliProbePolicy(max_output_bytes=512, timeout_seconds=2)
    run = AsyncMock(return_value=(0, "codex-cli 0.159.2\n"))
    monkeypatch.setattr("gta.completion.local.codex.profile._run_command", run)
    monkeypatch.setenv("OTHER_APP_API_KEY", "synthetic-key-not-for-local-auth")
    auth = codex_profile.state_home / "auth.json"
    auth.write_text("opaque native state; not read by GTA", encoding="utf-8")
    forbid_auth_contents(monkeypatch, auth)
    result = await plan_local_sign_in("openai", codex_profile=codex_profile, policy=policy)
    assert isinstance(result, LocalSignInPlan)
    assert result.argv == (str(codex_profile.native_executable), "-c", 'forced_login_method="chatgpt"', "login")
    assert result.environment_overrides == (("CODEX_HOME", str(codex_profile.state_home)),)
    assert result.version == "0.159.2" and result.expected_auth_mode == "subscription"
    run.assert_awaited_once()
    assert run.await_args.args == (str(codex_profile.native_executable), "--version")
    assert run.await_args.kwargs["policy"] is policy
    assert run.await_args.kwargs["env"]["CODEX_HOME"] == str(codex_profile.state_home)
    assert "OTHER_APP_API_KEY" not in run.await_args.kwargs["env"]
    assert not hasattr(result, "auth_state") and not hasattr(result, "capability_state")


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [
    "OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN", "OPENAI_BASE_URL",
    "OPENAI_API_BASE", "CODEX_BASE_URL", "OPENAI_FEDERATION_RULE_ID", "OPENAI_IDENTITY_TOKEN_FILE",
])
async def test_codex_conflicting_credentials_or_route_blocks_before_handoff(codex_profile, monkeypatch, name):
    run = AsyncMock()
    monkeypatch.setattr("gta.completion.local.codex.profile._run_command", run)
    monkeypatch.setenv(name, "synthetic-conflicting-setting")
    result = await plan_local_sign_in("openai", codex_profile=codex_profile)
    assert result == LocalSignInBlocked("openai", "credential_environment_conflict")
    assert "synthetic-conflicting-setting" not in repr(result)
    run.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("observed", [None, (1, "failed"), (0, "codex-cli 0.160.0\n")])
async def test_codex_unverified_version_has_no_auth_command(codex_profile, monkeypatch, observed):
    monkeypatch.setattr("gta.completion.local.codex.profile._run_command", AsyncMock(return_value=observed))
    assert await plan_local_sign_in("openai", codex_profile=codex_profile) == LocalSignInBlocked(
        "openai", "native_version_unverified")


@pytest.mark.asyncio
async def test_codex_invalid_profile_or_package_blocks_before_process(codex_profile, monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr("gta.completion.local.codex.profile._run_command", run)
    configuration = codex_profile.state_home / "config.toml"
    configuration.write_text('model_provider="unverified"', encoding="utf-8")
    assert await plan_local_sign_in("openai", codex_profile=codex_profile) == LocalSignInBlocked(
        "openai", "restricted_profile_invalid")
    configuration.unlink()
    metadata = codex_profile.native_executable.parents[3] / "package.json"
    metadata.write_text('{"name":"unofficial"}', encoding="utf-8")
    assert await plan_local_sign_in("openai", codex_profile=codex_profile) == LocalSignInBlocked(
        "openai", "native_cli_unavailable")
    run.assert_not_awaited()


@pytest.mark.asyncio
async def test_claude_plan_is_stock_auth_command_not_a_prompt_or_status_read(monkeypatch):
    monkeypatch.setattr("gta.completion.local.setup._credential_environment_conflict", lambda: False)
    monkeypatch.setattr("gta.completion.local.setup._cli_path", lambda: "C:/official/claude.exe")
    run = AsyncMock(return_value=(0, "2.1.281 (Claude Code)\n"))
    monkeypatch.setattr("gta.completion.local.setup._run_command", run)
    policy = CliProbePolicy(timeout_seconds=2)
    result = await plan_local_sign_in("anthropic", policy=policy)
    assert isinstance(result, LocalSignInPlan)
    assert result.argv == ("C:/official/claude.exe", "auth", "login")
    assert result.environment_overrides == ()
    assert result.version == "2.1.281" and result.expected_auth_mode == "subscription"
    run.assert_awaited_once_with("C:/official/claude.exe", "--version", policy=policy)


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict", [False, True])
async def test_claude_absence_and_credential_conflict_do_not_spawn(monkeypatch, conflict):
    run = AsyncMock()
    monkeypatch.setattr("gta.completion.local.setup._run_command", run)
    monkeypatch.setattr("gta.completion.local.setup._cli_path", lambda: None)
    if conflict:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-conflicting-key")
    else:
        monkeypatch.setattr("gta.completion.local.setup._credential_environment_conflict", lambda: False)
    assert await plan_local_sign_in("anthropic") == LocalSignInBlocked(
        "anthropic", "credential_environment_conflict" if conflict else "native_cli_unavailable")
    run.assert_not_awaited()


@pytest.mark.asyncio
async def test_claude_unavailable_version_never_produces_auth_plan(monkeypatch):
    monkeypatch.setattr("gta.completion.local.setup._credential_environment_conflict", lambda: False)
    monkeypatch.setattr("gta.completion.local.setup._cli_path", lambda: "C:/official/claude.exe")
    monkeypatch.setattr("gta.completion.local.setup._run_command", AsyncMock(return_value=None))
    assert await plan_local_sign_in("anthropic") == LocalSignInBlocked("anthropic", "native_version_unverified")


@pytest.mark.asyncio
async def test_verified_gemini_profile_is_manual_only_and_auth_contents_remain_opaque(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini.platform, "system", lambda: "Windows")
    monkeypatch.setattr(gemini.platform, "machine", lambda: "AMD64")
    home = tmp_path / "dedicated"
    (home / ".gemini").mkdir(parents=True)
    auth = home / ".gemini/oauth_creds.json"
    auth.write_text("opaque native auth", encoding="utf-8")
    package = tmp_path / "package"
    (package / "bundle").mkdir(parents=True)
    (package / "package.json").write_text(json.dumps({
        "name": "@google/gemini-cli", "version": "0.62.0", "bin": {"gemini": "bundle/gemini.js"},
    }), encoding="utf-8")
    bundle = package / "bundle/gemini.js"
    bundle.write_text("offline native fixture", encoding="utf-8")
    node = tmp_path / "node.exe"
    node.write_text("offline native fixture", encoding="utf-8")
    monkeypatch.setattr(gemini, "VERIFIED_BUNDLE_SHA256", gemini.bundle_digest(bundle.parent))
    forbid_auth_contents(monkeypatch, auth)
    run = AsyncMock()
    monkeypatch.setattr("gta.completion.local.setup._run_command", run)
    profile = gemini.GeminiLocalProfile(home, bundle, node)
    result = await plan_local_sign_in("google", gemini_profile=profile)
    assert isinstance(result, LocalSignInManual)
    assert result.state_home == home and result.version == "0.62.0"
    assert result.instructions and not hasattr(result, "argv")
    assert not hasattr(result, "auth_state") and not hasattr(result, "capability_state")
    run.assert_not_awaited()
    bundle.write_text("changed native bytes", encoding="utf-8")
    assert await plan_local_sign_in("google", gemini_profile=profile) == LocalSignInBlocked(
        "google", "native_cli_unavailable")
