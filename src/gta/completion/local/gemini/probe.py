"""Bounded native Gemini catalogue discovery without user material or inference."""

from __future__ import annotations

import asyncio
from dataclasses import replace

from ...errors import InvalidRequestError, ProviderCleanupError, UnavailableError
from ..json_rpc import ProtocolError
from ..probe import LocalCliStatus
from .profile import GeminiLocalProfile
from .protocol import DEFAULT_GEMINI_PROBE_POLICY, GeminiProbePolicy
from .session import RestrictedGeminiSession


async def probe_gemini_capability(*, profile: GeminiLocalProfile | None = None,
                                  policy: GeminiProbePolicy = DEFAULT_GEMINI_PROBE_POLICY) -> LocalCliStatus:
    status = LocalCliStatus("google", False, None, "unknown", "unknown", "unverified", "dedicated_profile_required")
    if profile is None:
        return status
    session = RestrictedGeminiSession(profile, policy)
    observed = replace(status, reason_code="restricted_profile_unverified")
    try:
        await asyncio.wait_for(session.open(), policy.total_seconds)
        observed = replace(status, installed=True, version=session.cli_version, models=session.models,
                           auth_state="signed_in", auth_mode="subscription", capability_state="ready",
                           reason_code="capability_verified")
    except InvalidRequestError:
        observed = replace(status, reason_code="restricted_profile_invalid")
    except UnavailableError:
        observed = replace(status, reason_code="native_profile_unavailable")
    except ProviderCleanupError:
        observed = replace(status, reason_code="capability_cleanup_failed")
    except (OSError, ValueError, ProtocolError, asyncio.TimeoutError):
        observed = replace(status, installed=session.process is not None, version=session.cli_version,
                           reason_code="acp_probe_failed")
    finally:
        if not await session.close():
            observed = replace(status, reason_code="capability_cleanup_failed")
    return observed
