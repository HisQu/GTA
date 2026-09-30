"""Bounded spawn races and cleanup receipts without native provider calls."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from gta.completion.errors import ProviderCleanupError
from gta.completion.local.probe import CliProbePolicy, _run_command
from gta.completion.local.process import close, launch
from tests.support.codex import FakeProcess


@pytest.mark.asyncio
async def test_cancelled_delayed_spawn_is_bounded_and_late_process_is_reaped():
    entered, release = asyncio.Event(), asyncio.Event()
    process = FakeProcess(lambda _: [])
    async def delayed(*args, **kwargs):
        entered.set()
        await release.wait()
        return process
    with patch("asyncio.create_subprocess_exec", side_effect=delayed):
        task = asyncio.create_task(launch("fixture", seconds=1, shutdown_seconds=0.01))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 0.1)
        assert not process.terminated
        release.set()
        for _ in range(20):
            if process.terminated:
                break
            await asyncio.sleep(0.001)
    assert process.terminated and process.stdin_closed


@pytest.mark.asyncio
async def test_spawn_timeout_is_nonretryable_if_process_creation_remains_uncertain():
    release = asyncio.Event()
    process = FakeProcess(lambda _: [])
    async def delayed(*args, **kwargs):
        await release.wait()
        return process
    with patch("asyncio.create_subprocess_exec", side_effect=delayed):
        with pytest.raises(ProviderCleanupError):
            await asyncio.wait_for(launch("fixture", seconds=0.05, shutdown_seconds=0.01), 0.5)
        release.set()
        for _ in range(20):
            if process.terminated:
                break
            await asyncio.sleep(0.001)
    assert process.terminated


@pytest.mark.asyncio
async def test_post_kill_wait_timeout_is_not_confirmed_cleanup():
    process = FakeProcess(lambda _: [])
    async def stuck():
        await asyncio.Event().wait()
    process.wait = stuck
    assert await asyncio.wait_for(close(process, 0.01), 0.5) is False


@pytest.mark.asyncio
async def test_native_version_read_timeout_and_cleanup_are_bounded():
    process = FakeProcess(lambda _: [])
    async def stuck():
        await asyncio.Event().wait()
    process.wait = stuck
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process):
        result = await asyncio.wait_for(_run_command("fixture", policy=CliProbePolicy(timeout_seconds=0.05)), 0.5)
    assert result is None and process.terminated
