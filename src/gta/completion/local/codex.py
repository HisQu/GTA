"""Read-only Codex App Server capability probe on the user's machine.

This does not grant completion readiness: App Server's agent tools still need a
proven execution boundary before GTA can expose a local Codex adapter.
"""

from __future__ import annotations

import asyncio
import json
import math
import shutil
from dataclasses import dataclass, field, replace
from typing import Any

from .probe import (
    DEFAULT_PROBE_POLICY,
    AuthMode,
    AuthState,
    CliProbePolicy,
    LocalCliModel,
    LocalCliStatus,
    probe_local_cli,
)


@dataclass(frozen=True, slots=True)
class CodexProbePolicy:
    total_seconds: float = 15.0
    shutdown_seconds: float = 2.0
    max_frame_bytes: int = 131_072
    max_messages_per_request: int = 32
    max_model_pages: int = 10
    cli: CliProbePolicy = field(default_factory=lambda: DEFAULT_PROBE_POLICY)

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or value <= 0
            for value in (self.total_seconds, self.shutdown_seconds)
        ):
            raise ValueError("Probe and shutdown timeouts must be positive and finite")
        if any(
            type(value) is not int or value <= 0
            for value in (
                self.max_frame_bytes, self.max_messages_per_request,
                self.max_model_pages,
            )
        ):
            raise ValueError("Probe limits must be positive integers")
        if not isinstance(self.cli, CliProbePolicy):
            raise TypeError("cli must be CliProbePolicy")


DEFAULT_CODEX_PROBE_POLICY = CodexProbePolicy()


class _ProtocolError(Exception):
    pass


async def _send(process: asyncio.subprocess.Process, message: dict[str, Any]) -> None:
    if process.stdin is None:
        raise _ProtocolError("App Server stdin unavailable")
    process.stdin.write((json.dumps(message, allow_nan=False) + "\n").encode())
    await process.stdin.drain()


async def _request(
    process: asyncio.subprocess.Process, request_id: int, method: str,
    params: dict[str, Any], policy: CodexProbePolicy,
) -> dict[str, Any]:
    await _send(process, {"id": request_id, "method": method, "params": params})
    if process.stdout is None:
        raise _ProtocolError("App Server stdout unavailable")
    for _ in range(policy.max_messages_per_request):
        try:
            line = await process.stdout.readline()
        except (ValueError, asyncio.LimitOverrunError) as error:
            raise _ProtocolError("App Server frame too large") from error
        if not line or len(line) > policy.max_frame_bytes:
            raise _ProtocolError("App Server ended or exceeded frame limit")
        try:
            frame = json.loads(line)
        except ValueError as error:
            raise _ProtocolError("Invalid App Server frame") from error
        if not isinstance(frame, dict):
            raise _ProtocolError("Invalid App Server frame")
        if "id" not in frame:
            # No turn was started; an execution event is a protocol violation.
            method_name = frame.get("method")
            if not isinstance(method_name, str) or method_name.startswith(
                ("item/", "turn/", "process/")
            ):
                raise _ProtocolError("Unexpected App Server execution event")
            continue
        if frame["id"] != request_id or "error" in frame:
            raise _ProtocolError("Unexpected App Server response")
        result = frame.get("result")
        if not isinstance(result, dict):
            raise _ProtocolError("Invalid App Server result")
        return result
    raise _ProtocolError("Too many App Server notifications")


def _auth(result: dict[str, Any]) -> tuple[AuthState, AuthMode]:
    account = result.get("account")
    if isinstance(account, dict):
        if account.get("type") == "chatgpt":
            return "signed_in", "subscription"
        if account.get("type") == "apiKey":
            return "signed_in", "api_key"
    if account is None and result.get("requiresOpenaiAuth") is True:
        return "signed_out", "unknown"
    return "unknown", "unknown"


async def _models(
    process: asyncio.subprocess.Process, policy: CodexProbePolicy,
) -> tuple[LocalCliModel, ...]:
    models: dict[str, LocalCliModel] = {}
    cursor: str | None = None
    seen: set[str] = set()
    for page in range(policy.max_model_pages):
        params: dict[str, Any] = {"limit": 100, "includeHidden": False}
        if cursor is not None:
            params["cursor"] = cursor
        result = await _request(process, page + 3, "model/list", params, policy)
        entries = result.get("data")
        if not isinstance(entries, list):
            raise _ProtocolError("Invalid model catalogue")
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("hidden") is True:
                continue
            model = entry.get("model")
            label = entry.get("displayName")
            if isinstance(model, str) and model:
                models[model] = LocalCliModel(
                    id=model,
                    label=label if isinstance(label, str) and label else model,
                )
        next_cursor = result.get("nextCursor")
        if next_cursor is None:
            return tuple(models.values())
        if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen:
            raise _ProtocolError("Invalid model catalogue cursor")
        seen.add(next_cursor)
        cursor = next_cursor
    raise _ProtocolError("Model catalogue exceeded page limit")


async def _close(process: asyncio.subprocess.Process, seconds: float) -> None:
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
        try:
            await asyncio.wait_for(process.wait(), seconds)
        except asyncio.TimeoutError:
            pass


async def probe_codex_capability(
    *, policy: CodexProbePolicy = DEFAULT_CODEX_PROBE_POLICY,
) -> LocalCliStatus:
    """Read structured account/model facts without a model request or login."""
    status = LocalCliStatus(
        "openai", False, None, "unknown", "unknown", "unverified", "probe_failed"
    )
    process: asyncio.subprocess.Process | None = None

    async def observe() -> LocalCliStatus:
        nonlocal status, process
        status = await probe_local_cli("openai", policy=policy.cli)
        if not status.installed or status.version is None:
            return replace(status, capability_state="unverified")
        executable = shutil.which("codex")
        if executable is None:
            return replace(status, capability_state="unverified",
                           reason_code="cli_absent")
        process = await asyncio.create_subprocess_exec(
            executable, "app-server", "--stdio",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=policy.max_frame_bytes + 1,
        )
        await _request(process, 1, "initialize", {
            "clientInfo": {
                "name": "gta_local_probe", "title": "GTA local probe", "version": "1",
            },
        }, policy)
        await _send(process, {"method": "initialized"})
        auth_state, auth_mode = _auth(
            await _request(process, 2, "account/read", {"refreshToken": False}, policy)
        )
        if auth_state != "signed_in" or auth_mode != "subscription":
            return replace(status, auth_state=auth_state, auth_mode=auth_mode,
                           capability_state="unverified",
                           reason_code="subscription_auth_required")
        models = await _models(process, policy)
        return replace(status, auth_state=auth_state, auth_mode=auth_mode,
                       capability_state="unverified", models=models,
                       reason_code="execution_boundary_unverified")

    try:
        return await asyncio.wait_for(observe(), policy.total_seconds)
    except (_ProtocolError, OSError, asyncio.TimeoutError):
        return replace(status, auth_state="unknown", auth_mode="unknown",
                       capability_state="unverified", models=(),
                       reason_code="app_server_probe_failed")
    finally:
        if process is not None:
            await _close(process, policy.shutdown_seconds)
