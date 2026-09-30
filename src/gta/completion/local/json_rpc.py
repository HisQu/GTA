"""Bounded newline JSON-RPC framing shared by native provider transports."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any


class ProtocolError(Exception):
    """A native provider's wire contract could not be verified."""


@dataclass(slots=True)
class FrameBudget:
    max_frames: int
    max_bytes: int
    frames: int = 0
    bytes: int = 0

    def consume(self, size: int) -> None:
        self.frames += 1
        self.bytes += size
        if self.frames > self.max_frames or self.bytes > self.max_bytes:
            raise ProtocolError("Native completion exceeded stream budget")


async def send(process: asyncio.subprocess.Process, message: dict[str, Any]) -> None:
    if process.stdin is None:
        raise ProtocolError("Native stdin unavailable")
    process.stdin.write((json.dumps(message, allow_nan=False) + "\n").encode())
    await process.stdin.drain()


async def read_frame(
    process: asyncio.subprocess.Process, max_frame_bytes: int, *, budget: FrameBudget | None = None,
) -> dict[str, Any]:
    if process.stdout is None:
        raise ProtocolError("Native stdout unavailable")
    try:
        line = await process.stdout.readline()
    except (ValueError, asyncio.LimitOverrunError) as error:
        raise ProtocolError("Native frame too large") from error
    if not line or len(line) > max_frame_bytes:
        raise ProtocolError("Native process ended or exceeded frame limit")
    if budget is not None:
        budget.consume(len(line))
    try:
        frame = json.loads(line)
    except ValueError as error:
        raise ProtocolError("Invalid native frame") from error
    if not isinstance(frame, dict) or ("id" in frame and "method" in frame):
        raise ProtocolError("Unexpected native client request")
    return frame
