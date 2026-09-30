"""Restricted completion rejection, transcript, usage and cleanup contracts."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from gta.completion import Message, ToolDefinition
from gta.completion.errors import InvalidRequestError, ProviderCleanupError
from gta.completion.local import (
    CodexLocalAdapter,
    CodexProbePolicy,
    local_completion_adapter,
)
from gta.completion.service import Credentials
from tests.support.codex import FakeProcess, response, turn_frames
from tests.support.codex import completion_request as request


async def complete(profile, process, *, value=None, policy=None):
    with patch("gta.completion.local.codex.profile._run_command", new_callable=AsyncMock,
               return_value=(0, "codex-cli 0.159.2\n")), patch(
        "asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process,
    ) as spawn:
        result = await CodexLocalAdapter(profile, policy=policy or CodexProbePolicy()).complete(
            value or request(), None,
        )
    return result, spawn


@pytest.mark.asyncio
@pytest.mark.parametrize("updates", [
    {"max_output_tokens": 10}, {"temperature": 0.3},
    {"tools": (ToolDefinition(name="forbidden", description="test", parameters={}),)},
])
async def test_unsupported_controls_are_rejected_before_any_spawn(codex_profile, updates):
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as spawn:
        with pytest.raises(InvalidRequestError):
            await CodexLocalAdapter(codex_profile).complete(request(**updates), None)
    spawn.assert_not_awaited()


@pytest.mark.asyncio
async def test_external_credentials_rejected_before_spawn(codex_profile):
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as spawn:
        with pytest.raises(InvalidRequestError):
            await CodexLocalAdapter(codex_profile).complete(request(), Credentials(api_key="fixture"))
    spawn.assert_not_awaited()


def test_factory_requires_explicit_profile_and_rejects_unknown_provider():
    with pytest.raises(InvalidRequestError):
        local_completion_adapter("openai")
    from gta.completion.errors import UnavailableError

    with pytest.raises(UnavailableError):
        local_completion_adapter("unknown-provider")


@pytest.mark.asyncio
async def test_exact_restricted_launch_and_native_cumulative_usage(codex_profile, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-inherit")
    monkeypatch.setenv("CODEX_HOME", str(codex_profile.state_home))
    process = FakeProcess(response)
    result, spawn = await complete(codex_profile, process)
    assert result.message.content == "Grüße"
    assert result.usage.input_tokens == 20 and result.usage.output_tokens == 7
    assert result.usage.cached_input_tokens == 4
    assert result.provider_model is None
    assert result.runtime_facts.cli_name == "codex-cli"
    assert result.runtime_facts.cli_version == "0.159.2"
    assert result.runtime_facts.sdk_name is result.runtime_facts.sdk_version is None
    assert spawn.await_count == 1
    assert process.terminated and process.stdin_closed
    args, options = spawn.await_args.args, spawn.await_args.kwargs
    assert args[0] == str(codex_profile.native_executable)
    assert args[1:4] == ("app-server", "--stdio", "--strict-config")
    assert "tools.experimental_request_user_input.enabled=false" in args
    assert "tools.update_plan.enabled=false" in args
    assert "OPENAI_API_KEY" not in options["env"]
    assert options["env"]["CODEX_HOME"] == str(codex_profile.state_home)
    assert options["env"]["USERPROFILE"] != str(codex_profile.state_home)
    thread = next(frame["params"] for frame in process.sent if frame["method"] == "thread/start")
    assert thread["environments"] == [] and thread["dynamicTools"] == []
    assert thread["selectedCapabilityRoots"] == [] and thread["ephemeral"] is True
    assert thread["sandbox"] == "read-only" and thread["approvalPolicy"] == "never"
    turn = next(frame["params"] for frame in process.sent if frame["method"] == "turn/start")
    assert turn["environments"] == [] and "maxOutputTokens" not in turn


@pytest.mark.asyncio
async def test_ordered_transcript_is_data_and_usage_absence_stays_unknown(codex_profile):
    def answer(frame):
        return [event for event in response(frame) if event.get("method") != "thread/tokenUsage/updated"]
    process = FakeProcess(answer)
    value = request().model_copy(update={"messages": (
        Message(role="system", content="Exact scholarly guidance"),
        Message(role="user", content="First"), Message(role="assistant", content="Prior answer"),
        Message(role="tool", tool_call_id="tool-1", content="Retrieved evidence"),
        Message(role="user", content="Next"),
    )})
    result, _ = await complete(codex_profile, process, value=value)
    thread = next(frame["params"] for frame in process.sent if frame["method"] == "thread/start")
    assert "Exact scholarly guidance" in thread["developerInstructions"]
    prompt = next(frame["params"]["input"][0]["text"] for frame in process.sent if frame["method"] == "turn/start")
    transcript = json.loads(prompt.split("\n", 2)[2])
    assert [message["role"] for message in transcript] == ["user", "assistant", "tool", "user"]
    assert transcript[2]["content"] == "Retrieved evidence"
    assert result.usage.input_tokens is None and result.usage.output_tokens is None


@pytest.mark.asyncio
@pytest.mark.parametrize("violation", ["commandExecution", "fileChange", "mcpToolCall", "dynamicToolCall", "question", "missing_thread", "missing_turn", "wrong_turn", "approval"])
async def test_native_tools_and_missing_identities_never_return_success(codex_profile, violation):
    def answer(frame):
        if frame.get("method") != "turn/start":
            return response(frame)
        events = turn_frames(frame)
        item_event = events[3]
        if violation == "approval":
            events.insert(2, {"id": 99, "method": "item/commandExecution/requestApproval", "params": {}})
        elif violation == "question":
            item_event["params"]["item"]["questions"] = [{"title": "forbidden"}]
        elif violation == "missing_thread":
            del item_event["params"]["threadId"]
        elif violation == "missing_turn":
            del item_event["params"]["turnId"]
        elif violation == "wrong_turn":
            item_event["params"]["turnId"] = "another-turn"
        else:
            item_event["params"]["item"]["type"] = violation
        return events
    process = FakeProcess(answer)
    with pytest.raises(ProviderCleanupError):
        await complete(codex_profile, process)
    assert process.terminated
    assert sum(frame["method"] == "turn/start" for frame in process.sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["write", "drain"])
async def test_partial_turn_submission_failure_is_not_retryable(codex_profile, failure):
    process = FakeProcess(response)
    original_write = process.stdin.write
    def write(data):
        original_write(data)
        if json.loads(data).get("method") == "turn/start" and failure == "write":
            raise BrokenPipeError("fixture")
    async def drain():
        if process.sent[-1]["method"] == "turn/start" and failure == "drain":
            raise BrokenPipeError("fixture")
    process.stdin.write, process.stdin.drain = write, drain
    with pytest.raises(ProviderCleanupError):
        await complete(codex_profile, process)
    assert process.terminated


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["frames", "bytes"])
async def test_aggregate_stream_budget_rejects_empty_id_flood(codex_profile, limit):
    def answer(frame):
        if frame.get("method") != "turn/start":
            return response(frame)
        events = turn_frames(frame)
        events[3:3] = [{"method": "item/completed", "params": {
            "threadId": "thread-1", "turnId": "turn-1", "item": {
                "type": "agentMessage", "id": str(index), "text": "", "phase": "final_answer",
            },
        }} for index in range(10)]
        return events
    process = FakeProcess(answer)
    policy = CodexProbePolicy(max_turn_frames=5) if limit == "frames" else CodexProbePolicy(max_turn_bytes=400)
    with pytest.raises(ProviderCleanupError):
        await complete(codex_profile, process, policy=policy)
    assert process.terminated


@pytest.mark.asyncio
async def test_cancel_pending_turn_preserves_cancellation_and_reaps_process(codex_profile):
    entered = asyncio.Event()
    def answer(frame):
        if frame.get("method") == "turn/start":
            entered.set()
            return []
        return response(frame)
    process = FakeProcess(answer)
    task = asyncio.create_task(complete(codex_profile, process))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.terminated and process.stdin_closed


@pytest.mark.asyncio
async def test_unconfirmed_cleanup_cannot_establish_success(codex_profile):
    process = FakeProcess(response)
    async def stuck_wait():
        await asyncio.Event().wait()
    process.wait = stuck_wait
    with pytest.raises(ProviderCleanupError):
        await complete(codex_profile, process, policy=CodexProbePolicy(shutdown_seconds=0.01))


@pytest.mark.asyncio
async def test_uncertain_launch_preserves_nonretryable_error_and_root_until_reaped(codex_profile):
    from gta.completion.local.codex.session import RestrictedCodexSession

    release = asyncio.Event()
    process = FakeProcess(response)
    sessions = []
    class ObservedSession(RestrictedCodexSession):
        def __init__(self, *args):
            super().__init__(*args)
            sessions.append(self)
    async def delayed(*args, **kwargs):
        await release.wait()
        return process
    with patch("gta.completion.local.codex.profile._run_command", new_callable=AsyncMock,
               return_value=(0, "codex-cli 0.159.2\n")), patch(
        "asyncio.create_subprocess_exec", side_effect=delayed,
    ), patch("gta.completion.local.codex.adapter.RestrictedCodexSession", ObservedSession):
        adapter = CodexLocalAdapter(codex_profile, policy=CodexProbePolicy(
            total_seconds=0.05, shutdown_seconds=0.01,
        ))
        with pytest.raises(ProviderCleanupError):
            await asyncio.wait_for(adapter.complete(request(), None), 0.5)
        root = sessions[0].root
        assert root is not None and root.exists() and sessions[0].launch_pending
        release.set()
        for _ in range(30):
            if not root.exists():
                break
            await asyncio.sleep(0.001)
    assert process.terminated and not root.exists()
