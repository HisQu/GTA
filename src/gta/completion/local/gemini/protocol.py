"""Gemini ACP policy and strict provider-owned notification contracts."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any, cast

from ..json_rpc import FrameBudget, ProtocolError, read_frame, send


@dataclass(frozen=True, slots=True)
class GeminiProbePolicy:
    total_seconds: float = 15.0
    shutdown_seconds: float = 2.0
    max_frame_bytes: int = 131_072
    max_startup_frames: int = 32
    max_turn_frames: int = 10_000
    max_turn_bytes: int = 8_388_608

    def __post_init__(self) -> None:
        if any(not isinstance(value, (int, float)) or isinstance(value, bool)
               or not math.isfinite(value) or value <= 0
               for value in (self.total_seconds, self.shutdown_seconds)):
            raise ValueError("Gemini timeouts must be positive and finite")
        if any(type(value) is not int or value <= 0 for value in (
            self.max_frame_bytes, self.max_startup_frames, self.max_turn_frames, self.max_turn_bytes,
        )):
            raise ValueError("Gemini protocol limits must be positive integers")


DEFAULT_GEMINI_PROBE_POLICY = GeminiProbePolicy()
_METADATA_UPDATES = frozenset({
    "available_commands_update", "current_mode_update", "config_option_update", "session_info_update",
})


def session_update(frame: dict[str, Any], session_id: str | None) -> dict[str, Any]:
    params = frame.get("params")
    if frame.get("method") != "session/update" or not isinstance(params, dict) or (
        session_id is not None and params.get("sessionId") != session_id
    ) or not isinstance(params.get("sessionId"), str) or not isinstance(params.get("update"), dict):
        raise ProtocolError("Unexpected Gemini notification or session identity")
    return cast(dict[str, Any], params["update"])


async def request(
    process: asyncio.subprocess.Process, request_id: int, method: str,
    params: dict[str, Any], policy: GeminiProbePolicy, session_id: str | None = None,
) -> dict[str, Any]:
    await send(process, {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
    budget = FrameBudget(policy.max_startup_frames, policy.max_turn_bytes)
    while True:
        frame = await read_frame(process, policy.max_frame_bytes, budget=budget)
        if frame.get("jsonrpc") != "2.0":
            raise ProtocolError("Invalid Gemini JSON-RPC version")
        if "id" not in frame:
            if session_update(frame, session_id).get("sessionUpdate") not in _METADATA_UPDATES:
                raise ProtocolError("Unexpected Gemini startup execution")
            continue
        if type(frame["id"]) is not int or frame["id"] != request_id or "error" in frame:
            raise ProtocolError("Gemini startup response is unavailable")
        result = frame.get("result")
        if not isinstance(result, dict):
            raise ProtocolError("Invalid Gemini response")
        return result
