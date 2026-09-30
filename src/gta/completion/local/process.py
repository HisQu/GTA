"""Bounded native process launch and confirmed cleanup."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from collections.abc import Callable
from typing import Any

from ..errors import ProviderCleanupError


def hidden_creationflags() -> int:
    """Hide Windows console children; other platforms have no creation flags."""
    if sys.platform == "win32":
        return subprocess.CREATE_NO_WINDOW
    return 0


async def close(process: asyncio.subprocess.Process, seconds: float) -> bool:
    """A second wait timeout is uncertainty, never a confirmed cleanup."""
    try:
        if process.stdin is not None:
            process.stdin.close()
        if process.returncode is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(process.wait(), seconds)
        except asyncio.TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await asyncio.wait_for(process.wait(), seconds)
    except (OSError, asyncio.TimeoutError):
        return False
    return process.returncode is not None


async def launch(
    executable: str, *args: str, seconds: float, shutdown_seconds: float,
    cleanup_callback: Callable[[bool], None] | None = None,
    **options: Any,
) -> asyncio.subprocess.Process:
    """Bound spawn and retain ownership of a process appearing after cancellation."""
    pending = asyncio.create_task(asyncio.create_subprocess_exec(executable, *args, **options))

    def reap_late(task: asyncio.Task[asyncio.subprocess.Process]) -> None:
        async def reap() -> None:
            cleaned = False
            if not task.cancelled():
                cleaned = task.exception() is not None or await close(task.result(), shutdown_seconds)
            if cleanup_callback is not None:
                cleanup_callback(cleaned)
        cleanup = asyncio.create_task(reap())
        cleanup.add_done_callback(lambda result: result.exception() if not result.cancelled() else None)

    try:
        return await asyncio.wait_for(asyncio.shield(pending), seconds)
    except (asyncio.CancelledError, asyncio.TimeoutError) as error:
        try:
            process = await asyncio.wait_for(asyncio.shield(pending), shutdown_seconds)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pending.add_done_callback(reap_late)
            if isinstance(error, asyncio.CancelledError):
                raise error
            raise ProviderCleanupError("Native process launch outcome is unconfirmed") from error
        except Exception:
            if cleanup_callback is not None:
                cleanup_callback(True)
            raise error
        cleaned = await close(process, shutdown_seconds)
        if cleanup_callback is not None:
            cleanup_callback(cleaned)
        if isinstance(error, asyncio.CancelledError):
            raise error
        if not cleaned:
            raise ProviderCleanupError("Native process launch cleanup is unconfirmed") from error
        raise error
    except Exception:
        if pending.done() and pending.exception() is not None and cleanup_callback is not None:
            cleanup_callback(True)
        raise
