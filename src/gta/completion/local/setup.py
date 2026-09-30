"""Provider-owned sign-in handoffs, separate from completion readiness.

Planning never signs in or submits inference. Commands are for an explicit local
terminal action with native, visible stdio; callers must not capture auth output.
Only the configured dedicated profile is selected. Recheck readiness separately
after the provider CLI exits. Installation/update channels are not inferred.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..errors import InvalidRequestError, UnavailableError
from .claude import _cli_path, _credential_environment_conflict
from .codex import profile as codex
from .gemini import profile as gemini
from .probe import (
    _VERSION,
    DEFAULT_PROBE_POLICY,
    CliProbePolicy,
    LocalProvider,
    _run_command,
)

_CODEX_CONFLICTING_ENV = (
    "OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN", "OPENAI_BASE_URL",
    "OPENAI_API_BASE", "CODEX_BASE_URL", "OPENAI_FEDERATION_RULE_ID", "OPENAI_IDENTITY_TOKEN_FILE",
)


@dataclass(frozen=True, slots=True)
class LocalSignInPlan:
    """Fixed native auth command, not evidence of sign-in or model readiness."""

    provider: LocalProvider
    argv: tuple[str, ...]
    environment_overrides: tuple[tuple[str, str], ...]
    version: str
    documentation_url: str
    expected_auth_mode: Literal["subscription"] = "subscription"


@dataclass(frozen=True, slots=True)
class LocalSignInManual:
    """Guidance only: no executable command or unrestricted REPL handoff."""

    provider: LocalProvider
    state_home: Path
    version: str
    instructions: tuple[str, ...]
    documentation_url: str


@dataclass(frozen=True, slots=True)
class LocalSignInBlocked:
    provider: str
    reason_code: Literal[
        "unsupported_provider", "dedicated_profile_required", "restricted_profile_invalid",
        "native_cli_unavailable", "native_version_unverified", "credential_environment_conflict",
    ]


async def plan_local_sign_in(
    provider: str, *, codex_profile: codex.CodexLocalProfile | None = None,
    gemini_profile: gemini.GeminiLocalProfile | None = None,
    policy: CliProbePolicy = DEFAULT_PROBE_POLICY,
) -> LocalSignInPlan | LocalSignInManual | LocalSignInBlocked:
    """Resolve only GTA-owned native actions; accept no caller command or env."""
    if provider == "openai":
        return await _codex_sign_in(codex_profile, policy)
    if provider == "google":
        return _gemini_manual_sign_in(gemini_profile)
    if provider == "anthropic":
        return await _claude_sign_in(policy)
    return LocalSignInBlocked(provider, "unsupported_provider")


async def _codex_sign_in(
    profile: codex.CodexLocalProfile | None, policy: CliProbePolicy,
) -> LocalSignInPlan | LocalSignInBlocked:
    if profile is None:
        return LocalSignInBlocked("openai", "dedicated_profile_required")
    if any(os.environ.get(name) for name in _CODEX_CONFLICTING_ENV):
        return LocalSignInBlocked("openai", "credential_environment_conflict")
    try:
        home = codex.validate_profile(profile)
        executable = codex.native_executable(profile)
    except InvalidRequestError:
        return LocalSignInBlocked("openai", "restricted_profile_invalid")
    except (OSError, UnavailableError):
        return LocalSignInBlocked("openai", "native_cli_unavailable")
    environment = {"CODEX_HOME": str(home)}
    # An absolute native executable needs no shell/PATH or API credential env.
    if system_root := os.environ.get("SYSTEMROOT"):
        environment["SYSTEMROOT"] = system_root
    try:
        version = await codex.verify_native(executable, environment, home, policy)
    except UnavailableError:
        return LocalSignInBlocked("openai", "native_version_unverified")
    return LocalSignInPlan("openai", (str(executable), "-c", 'forced_login_method="chatgpt"', "login"),
                           (("CODEX_HOME", str(home)),), version,
                           "https://learn.chatgpt.com/docs/auth")


def _gemini_manual_sign_in(
    profile: gemini.GeminiLocalProfile | None,
) -> LocalSignInManual | LocalSignInBlocked:
    if profile is None:
        return LocalSignInBlocked("google", "dedicated_profile_required")
    try:
        home = gemini.validate_home(profile)
        gemini.validate_profile(home)
        gemini.verify_bundle(profile)
    except InvalidRequestError:
        return LocalSignInBlocked("google", "restricted_profile_invalid")
    except (OSError, UnavailableError):
        return LocalSignInBlocked("google", "native_cli_unavailable")
    return LocalSignInManual("google", home, gemini.VERIFIED_GEMINI_VERSION, (
        "Stop GTA runners using this dedicated profile before manual sign-in.",
        "In a separate terminal, use the configured official Gemini CLI with GEMINI_CLI_HOME set to this state_home.",
        "Select Sign in with Google in the native auth menu (/auth), then exit without sending a prompt.",
        "Preserve GTA's dedicated profile settings contract; run the separate readiness recheck afterwards.",
    ), "https://geminicli.com/docs/get-started/authentication/")


async def _claude_sign_in(policy: CliProbePolicy) -> LocalSignInPlan | LocalSignInBlocked:
    if _credential_environment_conflict():
        return LocalSignInBlocked("anthropic", "credential_environment_conflict")
    executable = _cli_path()
    if executable is None:
        return LocalSignInBlocked("anthropic", "native_cli_unavailable")
    observed = await _run_command(executable, "--version", policy=policy)
    version = _VERSION.search(observed[1]) if observed is not None and observed[0] == 0 else None
    if version is None:
        return LocalSignInBlocked("anthropic", "native_version_unverified")
    return LocalSignInPlan("anthropic", (executable, "auth", "login"), (), version.group(),
                           "https://code.claude.com/docs/en/cli-reference")
