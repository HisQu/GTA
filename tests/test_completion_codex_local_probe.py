"""Read-only restricted Codex readiness tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from gta.completion.local import (
    CodexProbePolicy,
    probe_codex_capability,
)
from tests.support.codex import FakeProcess, response


@pytest.mark.asyncio
async def test_no_profile_never_reads_personal_auth_or_spawns():
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as spawn:
        status = await probe_codex_capability()
    assert status.capability_state == "unverified"
    assert status.reason_code == "dedicated_profile_required"
    assert status.auth_state == "unknown" and not status.models
    spawn.assert_not_awaited()


@pytest.mark.asyncio
async def test_restricted_probe_has_no_turn_and_requires_cleanup(codex_profile):
    process = FakeProcess(response)
    with patch("gta.completion.local.codex.profile._run_command", new_callable=AsyncMock,
               return_value=(0, "codex-cli 0.159.2\n")), patch(
        "asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process,
    ):
        status = await probe_codex_capability(profile=codex_profile)
    assert status.capability_state == "ready"
    assert [model.id for model in status.models] == ["model-a", "model-b"]
    assert "private" not in repr(status)
    assert process.terminated and process.stdin_closed
    assert "turn/start" not in [frame["method"] for frame in process.sent]


@pytest.mark.asyncio
async def test_unknown_native_version_is_blocked_before_app_server(codex_profile):
    with patch("gta.completion.local.codex.profile._run_command", new_callable=AsyncMock,
               return_value=(0, "codex-cli 0.160.0\n")), patch(
        "asyncio.create_subprocess_exec", new_callable=AsyncMock,
    ) as spawn:
        status = await probe_codex_capability(profile=codex_profile)
    assert status.capability_state == "unverified" and not status.models
    spawn.assert_not_awaited()


@pytest.mark.asyncio
async def test_signed_out_is_read_only_and_never_catalogues_models(codex_profile):
    def answer(frame):
        if frame.get("method") == "account/read":
            return [{"id": frame["id"], "result": {"account": None, "requiresOpenaiAuth": True}}]
        return response(frame)
    process = FakeProcess(answer)
    with patch("gta.completion.local.codex.profile._run_command", new_callable=AsyncMock,
               return_value=(0, "codex-cli 0.159.2\n")), patch(
        "asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process,
    ):
        status = await probe_codex_capability(profile=codex_profile)
    assert status.auth_state == "signed_out" and status.capability_state == "unverified"
    assert [frame["method"] for frame in process.sent] == ["initialize", "initialized", "account/read"]


@pytest.mark.parametrize("kwargs", [
    {"total_seconds": float("inf")}, {"shutdown_seconds": 0},
    {"max_model_pages": True}, {"max_turn_frames": 0}, {"max_turn_bytes": 0},
])
def test_positive_bounded_policy(kwargs):
    with pytest.raises(ValueError):
        CodexProbePolicy(**kwargs)
