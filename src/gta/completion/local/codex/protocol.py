"""Bounded newline JSON-RPC transport and confirmed native process cleanup."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass, field
from typing import Any

from ..probe import DEFAULT_PROBE_POLICY, CliProbePolicy


@dataclass(frozen=True, slots=True)
class CodexProbePolicy:
    total_seconds: float = 15.0
    shutdown_seconds: float = 2.0
    max_frame_bytes: int = 131_072
    max_messages_per_request: int = 32
    max_model_pages: int = 10
    max_turn_frames: int = 10_000
    max_turn_bytes: int = 8_388_608
    cli: CliProbePolicy = field(default_factory=lambda: DEFAULT_PROBE_POLICY)

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or value <= 0
            for value in (self.total_seconds, self.shutdown_seconds)
        ):
            raise ValueError("Probe and shutdown timeouts must be positive and finite")
        if any(type(value) is not int or value <= 0 for value in (
            self.max_frame_bytes, self.max_messages_per_request, self.max_model_pages,
            self.max_turn_frames, self.max_turn_bytes,
        )):
            raise ValueError("Probe limits must be positive integers")
        if not isinstance(self.cli, CliProbePolicy):
            raise TypeError("cli must be CliProbePolicy")


DEFAULT_CODEX_PROBE_POLICY = CodexProbePolicy()


class ProtocolError(Exception):
    """The restricted App Server contract could not be verified."""


@dataclass(slots=True)
class FrameBudget:
    frames: int = 0
    bytes: int = 0

    def consume(self, size: int, policy: CodexProbePolicy) -> None:
        self.frames += 1
        self.bytes += size
        if self.frames > policy.max_turn_frames or self.bytes > policy.max_turn_bytes:
            raise ProtocolError("Native completion exceeded stream budget")


async def send(process: asyncio.subprocess.Process, message: dict[str, Any]) -> None:
    if process.stdin is None:
        raise ProtocolError("App Server stdin unavailable")
    process.stdin.write((json.dumps(message, allow_nan=False) + "\n").encode())
    await process.stdin.drain()


async def read(
    process: asyncio.subprocess.Process, policy: CodexProbePolicy, *,
    budget: FrameBudget | None = None,
) -> dict[str, Any]:
    if process.stdout is None:
        raise ProtocolError("App Server stdout unavailable")
    try:
        line = await process.stdout.readline()
    except (ValueError, asyncio.LimitOverrunError) as error:
        raise ProtocolError("App Server frame too large") from error
    if not line or len(line) > policy.max_frame_bytes:
        raise ProtocolError("App Server ended or exceeded frame limit")
    if budget is not None:
        budget.consume(len(line), policy)
    try:
        frame = json.loads(line)
    except ValueError as error:
        raise ProtocolError("Invalid App Server frame") from error
    if not isinstance(frame, dict) or ("id" in frame and "method" in frame):
        # Never answer approval, auth refresh, elicitation or native tool requests.
        raise ProtocolError("Unexpected App Server request")
    return frame


async def request(
    process: asyncio.subprocess.Process, request_id: int, method: str,
    params: dict[str, Any], policy: CodexProbePolicy,
) -> dict[str, Any]:
    await send(process, {"id": request_id, "method": method, "params": params})
    for _ in range(policy.max_messages_per_request):
        frame = await read(process, policy)
        if "id" not in frame:
            method_name = frame.get("method")
            if not isinstance(method_name, str) or method_name.startswith(
                ("item/", "turn/", "process/")
            ):
                raise ProtocolError("Unexpected App Server execution event")
            continue
        if type(frame["id"]) is not int or frame["id"] != request_id or "error" in frame:
            raise ProtocolError("Unexpected App Server response")
        result = frame.get("result")
        if not isinstance(result, dict):
            raise ProtocolError("Invalid App Server result")
        return result
    raise ProtocolError("Too many App Server notifications")
