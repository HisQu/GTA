"""Read-only account/model probe through the verified dedicated Codex profile."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

from ...errors import (
    AuthenticationError,
    InvalidRequestError,
    ProviderCleanupError,
    UnavailableError,
)
from ..probe import (
    AuthMode,
    AuthState,
    LocalCliModel,
    LocalCliStatus,
)
from .profile import VERIFIED_CODEX_VERSION, CodexLocalProfile
from .protocol import (
    DEFAULT_CODEX_PROBE_POLICY,
)
from .protocol import (
    CodexProbePolicy as CodexProbePolicy,
)
from .protocol import (
    ProtocolError as _ProtocolError,
)
from .protocol import (
    request as _request,
)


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


async def probe_codex_capability(
    *, policy: CodexProbePolicy = DEFAULT_CODEX_PROBE_POLICY,
    profile: CodexLocalProfile | None = None,
) -> LocalCliStatus:
    """No personal authentication or App Server discovery without a profile."""
    if profile is None:
        return LocalCliStatus("openai", False, None, "unknown", "unknown",
                              "unverified", "dedicated_profile_required")
    return await _probe_restricted(profile, policy)


async def _probe_restricted(
    profile: CodexLocalProfile, policy: CodexProbePolicy,
) -> LocalCliStatus:
    from .session import RestrictedCodexSession

    session = RestrictedCodexSession(profile, policy)
    status = LocalCliStatus("openai", False, None, "unknown", "unknown",
                            "unverified", "restricted_profile_unverified")

    async def observe() -> LocalCliStatus:
        await session.open()
        await session.start_thread(session.models[0].id)
        return replace(status, installed=True, version=VERIFIED_CODEX_VERSION,
                       auth_state=session.auth_state, auth_mode=session.auth_mode,
                       models=session.models, capability_state="ready",
                       reason_code="capability_verified")

    try:
        observed = await asyncio.wait_for(observe(), policy.total_seconds)
    except AuthenticationError:
        observed = replace(status, installed=True, version=VERIFIED_CODEX_VERSION,
                           auth_state=session.auth_state, auth_mode=session.auth_mode,
                           reason_code="subscription_auth_required")
    except InvalidRequestError:
        observed = replace(status, reason_code="restricted_profile_invalid")
    except UnavailableError:
        observed = replace(status, reason_code="native_version_unverified")
    except ProviderCleanupError:
        observed = replace(status, reason_code="capability_cleanup_failed")
    except (OSError, _ProtocolError, asyncio.TimeoutError):
        observed = replace(status, reason_code="app_server_probe_failed")
    finally:
        if not await session.close():
            observed = replace(status, reason_code="capability_cleanup_failed")
    return observed
