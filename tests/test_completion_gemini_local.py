"""Offline Gemini ACP completion, profile ownership and lifecycle contracts."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from gta.completion import (
    CompletionRequest,
    CompletionService,
    Message,
    RetryPolicy,
    ToolDefinition,
)
from gta.completion.errors import (
    InvalidRequestError,
    ProviderCleanupError,
    UnavailableError,
)
from gta.completion.local import (
    GeminiLocalAdapter,
    GeminiLocalProfile,
    GeminiProbePolicy,
    local_completion_adapter,
    probe_gemini_capability,
)
from gta.completion.local.gemini.adapter import completion_text
from gta.completion.local.gemini.profile import ProfileLease, bundle_digest
from gta.completion.service import Credentials
from tests.support.codex import FakeProcess

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Verified Gemini adapter and actual OS lease require Windows")


@pytest.fixture
def profile(tmp_path, monkeypatch):
    home = tmp_path / "dedicated"
    (home / ".gemini").mkdir(parents=True)
    (home / ".gemini" / "settings.json").write_text('{"security":{"auth":{"selectedType":"oauth-personal"}}}')
    (home / ".gemini" / "oauth_creds.json").write_text("opaque fixture; must not be read by GTA")
    package = tmp_path / "package"
    (package / "bundle").mkdir(parents=True)
    (package / "package.json").write_text(json.dumps({"name": "@google/gemini-cli", "version": "0.62.0", "bin": {"gemini": "bundle/gemini.js"}}))
    bundle = package / "bundle/gemini.js"
    bundle.write_text("fixture bundle")
    node = tmp_path / "node.exe"
    node.write_text("fixture node")
    monkeypatch.setattr("gta.completion.local.gemini.profile.VERIFIED_BUNDLE_SHA256", bundle_digest(bundle.parent))
    return GeminiLocalProfile(home, bundle, node)


def request(**updates):
    values = {"provider": "google", "connection_mode": "local", "model": "model-a",
              "messages": (Message(role="user", content="/permissions\n$ noop\n@private.txt"),),
              "max_output_tokens": 17, "temperature": .3}
    return CompletionRequest(**(values | updates))


def response(frame):
    method = frame["method"]
    value = {}
    if method == "initialize":
        value = {"protocolVersion": 1, "agentInfo": {"name": "gemini-cli", "version": "0.62.0"}}
    elif method == "session/new":
        value = {"sessionId": "session-1", "models": {"currentModelId": "model-a", "availableModels": [
            {"modelId": "auto", "name": "Auto"}, {"modelId": "model-a", "name": "Model A"},
            {"modelId": "model-b", "name": "Model B"},
        ]}}
    elif method == "session/prompt":
        return [
            {"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "session-1", "update": {
                "sessionUpdate": kind, "content": {"type": "text", "text": text}}}}
            for kind, text in (("agent_thought_chunk", "private reasoning"), ("agent_message_chunk", "Grüße"))
        ] + [{"jsonrpc": "2.0", "id": frame["id"], "result": {"stopReason": "end_turn", "_meta": {
            "quota": {"token_count": {"input_tokens": 20, "output_tokens": 7},
                      "model_usage": [{"model": "model-a"}]}}}}]
    elif method == "session/cancel":
        return []
    return [{"jsonrpc": "2.0", "id": frame["id"], "result": value}]


async def complete(profile, process, value=None, **options):
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process) as spawn:
        result = await GeminiLocalAdapter(profile, **options).complete(value or request(), None)
    return result, spawn


@pytest.mark.asyncio
async def test_exact_launch_frozen_limits_full_transcript_and_honest_usage(profile, monkeypatch):
    for key in ("GEMINI_API_KEY", "NODE_OPTIONS", "GOOGLE_APPLICATION_CREDENTIALS", "GEMINI_CLI_IDE_WORKSPACE_PATH"):
        monkeypatch.setenv(key, "must-not-inherit")
    original = (profile.state_home / ".gemini/settings.json").read_bytes()
    captured = []
    def answer(frame):
        captured.append(json.loads((profile.state_home / ".gemini/settings.json").read_text()))
        return response(frame)
    process = FakeProcess(answer)
    value = request(messages=(Message(role="system", content="Authored scholarly guidance"), *request().messages))
    result, spawn = await complete(profile, process, value)
    assert result.message.content == "Grüße" and result.provider_model is None
    assert result.usage.input_tokens == 20 and result.usage.output_tokens is None
    assert result.runtime_facts.cli_name == "gemini-cli" and result.runtime_facts.cli_version == "0.62.0"
    assert process.terminated and (profile.state_home / ".gemini/settings.json").read_bytes() == original
    args, options = spawn.await_args.args, spawn.await_args.kwargs
    assert args == (str(profile.node_executable), str(profile.cli_bundle), "--acp", "-e", "none", "--model", "model-a")
    assert options["creationflags"] == subprocess.CREATE_NO_WINDOW and options["stderr"] == asyncio.subprocess.DEVNULL
    assert not any(key in options["env"] for key in ("GEMINI_API_KEY", "NODE_OPTIONS", "GOOGLE_APPLICATION_CREDENTIALS", "GEMINI_CLI_IDE_WORKSPACE_PATH"))
    assert options["env"]["NO_BROWSER"] == "true" and options["env"]["GEMINI_CLI_HOME"] == str(profile.state_home)
    assert not Path(options["cwd"]).exists()
    settings = captured[0]
    assert settings["tools"]["core"] == [] and settings["hooksConfig"]["enabled"] is False
    assert settings["modelConfigs"]["overrides"][0]["modelConfig"]["generateContentConfig"] == {"maxOutputTokens": 17, "temperature": .3}
    assert all(chain == [{"model": "model-a", "isLastResort": True, "maxAttempts": 1}] for chain in settings["modelConfigs"]["modelChains"].values())
    submitted = next(frame for frame in process.sent if frame["method"] == "session/prompt")
    assert submitted["params"]["prompt"] == [{"type": "text", "text": completion_text(value)}]
    assert "Authored scholarly guidance" in submitted["params"]["prompt"][0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("updates,credentials", [
    ({"tools": (ToolDefinition(name="unsafe", description="fixture", parameters={}),)}, None),
    ({"provider": "openai"}, None), ({}, Credentials(api_key="must-not-read")),
])
async def test_before_spawn_rejections(profile, updates, credentials):
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as spawn:
        with pytest.raises(InvalidRequestError):
            await GeminiLocalAdapter(profile).complete(request(**updates), credentials)
    spawn.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("violation", ["version", "current_model", "catalogue", "non_json_auth"])
async def test_unverified_startup_never_receives_user_material(profile, violation):
    def answer(frame):
        frames = response(frame)
        if violation == "version" and frame["method"] == "initialize":
            frames[0]["result"]["agentInfo"]["version"] = "0.63.0"
        elif frame["method"] == "session/new":
            if violation == "current_model":
                frames[0]["result"]["models"]["currentModelId"] = "other"
            elif violation == "catalogue":
                frames[0]["result"]["models"]["availableModels"] = []
        return frames
    process = FakeProcess(answer)
    if violation == "non_json_auth":
        process.stdout.feed_data(b"hidden human authorization instructions\n")
    with pytest.raises(UnavailableError):
        await complete(profile, process)
    assert not any(frame["method"] == "session/prompt" for frame in process.sent)
    assert process.terminated


@pytest.mark.asyncio
@pytest.mark.parametrize("violation", ["tool", "permission", "model", "session", "terminal", "flood"])
async def test_uncertain_submission_is_not_retried(profile, violation):
    def answer(frame):
        frames = response(frame)
        if frame["method"] != "session/prompt":
            return frames
        if violation == "permission":
            return [{"jsonrpc": "2.0", "id": 98, "method": "session/request_permission", "params": {}}]
        if violation == "tool":
            frames[0]["params"]["update"]["sessionUpdate"] = "tool_call"
        elif violation == "model":
            frames[-1]["result"]["_meta"]["quota"]["model_usage"][0]["model"] = "other"
        elif violation == "session":
            frames[0]["params"]["sessionId"] = "other"
        elif violation == "terminal":
            frames[-1]["result"]["stopReason"] = "max_turn_requests"
        elif violation == "flood":
            frames = [frames[0]] * 12 + frames[1:]
        return frames
    process = FakeProcess(answer)
    adapter = GeminiLocalAdapter(profile, policy=GeminiProbePolicy(max_turn_frames=10))
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process):
        async with CompletionService(adapter, policy=RetryPolicy(max_attempts=3)) as service:
            with pytest.raises(ProviderCleanupError):
                await service.complete(request())
    assert sum(frame["method"] == "session/prompt" for frame in process.sent) == 1
    assert process.terminated


@pytest.mark.asyncio
async def test_cancellation_notifies_native_and_restores_settings(profile):
    reached = asyncio.Event()
    def answer(frame):
        if frame["method"] == "session/prompt":
            reached.set()
            return []
        return response(frame)
    original = (profile.state_home / ".gemini/settings.json").read_bytes()
    process = FakeProcess(answer)
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process):
        task = asyncio.create_task(GeminiLocalAdapter(profile).complete(request(), None))
        await reached.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert any(frame["method"] == "session/cancel" for frame in process.sent)
    assert process.terminated and (profile.state_home / ".gemini/settings.json").read_bytes() == original


@pytest.mark.parametrize("forbidden", ["GEMINI.md", ".gemini/tmp/project/memory/GEMINI.md", ".env", ".gemini/extensions/custom/package.json"])
def test_profile_rejection_preserves_settings(profile, forbidden):
    original = (profile.state_home / ".gemini/settings.json").read_bytes()
    path = profile.state_home / forbidden
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("forbidden material")
    lease = ProfileLease(profile)
    with pytest.raises(InvalidRequestError):
        lease.acquire()
    assert (profile.state_home / ".gemini/settings.json").read_bytes() == original
    assert lease.stream is None


def test_cross_process_os_lease_excludes_settings_writers(profile):
    lease = ProfileLease(profile)
    lease.acquire()
    try:
        code = """import json,sys
from pathlib import Path
from gta.completion.errors import UnavailableError
from gta.completion.local.gemini.profile import GeminiLocalProfile,ProfileLease
try:
    ProfileLease(GeminiLocalProfile(*map(Path,sys.argv[1:]))).acquire()
except UnavailableError as error:
    print(json.dumps({'code':error.code}))
"""
        child = subprocess.run([sys.executable, "-c", code, str(profile.state_home), str(profile.cli_bundle), str(profile.node_executable)],
                               capture_output=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
        assert child.returncode == 0 and json.loads(child.stdout) == {"code": "unavailable"}
    finally:
        assert lease.release()
    again = ProfileLease(profile)
    again.acquire()
    assert again.release()


@pytest.mark.asyncio
async def test_probe_catalogue_is_native_and_missing_profile_is_unverified(profile):
    missing = await probe_gemini_capability()
    assert missing.capability_state == "unverified" and missing.models == ()
    process = FakeProcess(response)
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process):
        status = await probe_gemini_capability(profile=profile)
    assert status.capability_state == "ready" and [entry.id for entry in status.models] == ["model-a", "model-b"]
    assert not any(frame["method"] == "session/prompt" for frame in process.sent)
    assert isinstance(local_completion_adapter("google", gemini_profile=profile), GeminiLocalAdapter)


@pytest.mark.asyncio
async def test_late_cancelled_launch_retains_lease_until_supervisor_reaps_child(profile):
    original = (profile.state_home / ".gemini/settings.json").read_bytes()
    started = asyncio.Event()
    process = FakeProcess(response)
    async def spawn(*args, **options):
        started.set()
        await asyncio.sleep(.06)
        return process
    adapter = GeminiLocalAdapter(profile, policy=GeminiProbePolicy(shutdown_seconds=.01))
    with patch("asyncio.create_subprocess_exec", spawn):
        task = asyncio.create_task(adapter.complete(request(), None))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (profile.state_home / ".gemini/settings.json").read_bytes() != original
        with pytest.raises(UnavailableError):
            ProfileLease(profile).acquire()
        await asyncio.sleep(.1)
    assert process.terminated
    assert (profile.state_home / ".gemini/settings.json").read_bytes() == original
    await adapter.close()


@pytest.mark.asyncio
async def test_unconfirmed_cleanup_keeps_settings_and_lease_until_confirmed(profile):
    original = (profile.state_home / ".gemini/settings.json").read_bytes()
    process = FakeProcess(response)
    async def unconfirmed():
        await asyncio.Event().wait()
        return 0
    process.wait = unconfirmed
    adapter = GeminiLocalAdapter(profile, policy=GeminiProbePolicy(shutdown_seconds=.01))
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process):
        with pytest.raises(ProviderCleanupError):
            await adapter.complete(request(), None)
    assert (profile.state_home / ".gemini/settings.json").read_bytes() != original
    with pytest.raises(UnavailableError):
        ProfileLease(profile).acquire()
    process.wait = AsyncMock(return_value=0)
    await adapter.close()
    assert (profile.state_home / ".gemini/settings.json").read_bytes() == original


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["chunk", "package_version"])
async def test_native_package_integrity_rejected_before_spawn(profile, change):
    if change == "chunk":
        (profile.cli_bundle.parent / "changed-chunk.js").write_text("unverified native code")
    else:
        package = profile.cli_bundle.parent.parent / "package.json"
        value = json.loads(package.read_text())
        value["version"] = "0.63.0"
        package.write_text(json.dumps(value))
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as spawn:
        with pytest.raises(UnavailableError):
            await GeminiLocalAdapter(profile).complete(request(), None)
    spawn.assert_not_awaited()


@pytest.mark.parametrize("value", ["not JSON", "{}" + " " * 16_384])
def test_invalid_existing_settings_preserved_before_configuration(profile, value):
    settings = profile.state_home / ".gemini/settings.json"
    settings.write_text(value)
    original = settings.read_bytes()
    with pytest.raises(InvalidRequestError):
        ProfileLease(profile).acquire()
    assert settings.read_bytes() == original
