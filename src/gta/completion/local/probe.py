"""Bounded CLI probes. No probe signs in or sends a model request."""

from __future__ import annotations

import asyncio
import json
import math
import re
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .codex.profile import CodexLocalProfile
    from .gemini.profile import GeminiLocalProfile

LocalProvider = Literal["openai", "google", "anthropic"]
AuthState = Literal["signed_in", "signed_out", "unknown"]
AuthMode = Literal["subscription", "api_key", "unknown"]
CapabilityState = Literal["unverified", "ready"]

_EXECUTABLES: dict[LocalProvider, str] = {
    "openai": "codex",
    "google": "gemini",
    "anthropic": "claude",
}
_VERSION = re.compile(r"\b\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?\b")

@dataclass(frozen=True, slots=True)
class CliProbePolicy:
    max_output_bytes: int = 4096
    timeout_seconds: float = 4.0

    def __post_init__(self) -> None:
        if type(self.max_output_bytes) is not int or self.max_output_bytes <= 0:
            raise ValueError("max_output_bytes must be a positive integer")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive and finite")


DEFAULT_PROBE_POLICY = CliProbePolicy()


@dataclass(frozen=True, slots=True)
class LocalCliModel:
    id: str
    label: str
    resolved_model: str | None = None


@dataclass(frozen=True, slots=True)
class LocalCliStatus:
    provider: LocalProvider
    installed: bool
    version: str | None
    auth_state: AuthState
    auth_mode: AuthMode
    capability_state: CapabilityState
    reason_code: str
    models: tuple[LocalCliModel, ...] = ()


async def _run_command(
    executable: str, *args: str, policy: CliProbePolicy = DEFAULT_PROBE_POLICY,
    env: Mapping[str, str] | None = None, cwd: Path | None = None,
    creationflags: int = 0,
    cleanup_callback: Callable[[bool], None] | None = None,
) -> tuple[int, str] | None:
    """Read a short CLI diagnostic and stop processes that hang or flood output."""
    from .process import close, launch

    try:
        process = await launch(
            executable,
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env, cwd=cwd, creationflags=creationflags,
            seconds=policy.timeout_seconds, shutdown_seconds=policy.timeout_seconds,
            cleanup_callback=cleanup_callback,
        )
    except (OSError, ValueError, asyncio.TimeoutError):
        return None

    async def collect() -> tuple[int, str] | None:
        assert process.stdout is not None
        output = await process.stdout.read(policy.max_output_bytes + 1)
        if len(output) > policy.max_output_bytes:
            return None
        exit_code = await process.wait()
        return exit_code, output.decode("utf-8", errors="replace")

    result: tuple[int, str] | None = None
    try:
        result = await asyncio.wait_for(collect(), policy.timeout_seconds)
    except asyncio.TimeoutError:
        pass
    finally:
        cleaned = True
        if process.returncode is None:
            cleaned = await close(process, policy.timeout_seconds)
            if not cleaned:
                result = None
        if cleanup_callback is not None:
            cleanup_callback(cleaned)
    return result


def _codex_auth(result: tuple[int, str] | None) -> tuple[AuthState, AuthMode]:
    if result is None:
        return "unknown", "unknown"
    exit_code, output = result
    normalized = output.casefold()
    if exit_code == 0:
        if "chatgpt" in normalized:
            return "signed_in", "subscription"
        if "api key" in normalized or "api-key" in normalized:
            return "signed_in", "api_key"
        return "signed_in", "unknown"
    if "not logged in" in normalized or "not authenticated" in normalized:
        return "signed_out", "unknown"
    return "unknown", "unknown"


def _claude_auth(result: tuple[int, str] | None) -> tuple[AuthState, AuthMode]:
    if result is None or result[0] != 0:
        return "unknown", "unknown"
    try:
        payload = json.loads(result[1])
    except (ValueError, TypeError):
        return "unknown", "unknown"
    if not isinstance(payload, dict):
        return "unknown", "unknown"
    if payload.get("loggedIn") is False:
        return "signed_out", "unknown"
    if payload.get("loggedIn") is not True:
        return "unknown", "unknown"
    method = payload.get("authMethod")
    if method == "claude.ai":
        return "signed_in", "subscription"
    if method == "apiKey":
        return "signed_in", "api_key"
    return "signed_in", "unknown"


async def probe_local_cli(
    provider: LocalProvider, *, policy: CliProbePolicy = DEFAULT_PROBE_POLICY
) -> LocalCliStatus:
    """Report installation/auth facts without asserting safe model capabilities."""
    if provider not in _EXECUTABLES:
        raise ValueError("Unsupported local provider")
    executable = shutil.which(_EXECUTABLES[provider])
    capability: CapabilityState = "unverified"
    if executable is None:
        return LocalCliStatus(
            provider, False, None, "unknown", "unknown", capability, "cli_absent"
        )

    version_result = await _run_command(executable, "--version", policy=policy)
    version_match = (
        _VERSION.search(version_result[1])
        if version_result is not None and version_result[0] == 0
        else None
    )
    version = version_match.group() if version_match else None
    auth_state: AuthState = "unknown"
    auth_mode: AuthMode = "unknown"
    if provider == "openai" and version is not None:
        auth_state, auth_mode = _codex_auth(
            await _run_command(executable, "login", "status", policy=policy)
        )
    elif provider == "anthropic" and version is not None:
        auth_state, auth_mode = _claude_auth(
            await _run_command(executable, "auth", "status", "--json", policy=policy)
        )
    reason = "version_unavailable" if version is None else "capability_unverified"
    return LocalCliStatus(
        provider, True, version, auth_state, auth_mode, capability, reason
    )


async def probe_local_providers(
    *, policy: CliProbePolicy = DEFAULT_PROBE_POLICY,
    codex_profile: CodexLocalProfile | None = None,
    gemini_profile: GeminiLocalProfile | None = None,
) -> tuple[LocalCliStatus, ...]:
    """Observe local providers in stable order, including Codex account/models."""
    from .claude import probe_claude_capability
    from .codex import CodexProbePolicy, probe_codex_capability
    from .gemini import probe_gemini_capability

    return tuple(
        await asyncio.gather(
            probe_codex_capability(policy=CodexProbePolicy(cli=policy), profile=codex_profile),
            probe_gemini_capability(profile=gemini_profile),
            probe_claude_capability(probe_policy=policy),
        )
    )
