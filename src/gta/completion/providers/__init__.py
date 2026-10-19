"""API completion adapters; credentials and SDK clients are scoped to one call."""

from __future__ import annotations

from collections.abc import Callable

from ..errors import InvalidRequestError
from ..policy import CLIENT_TIMEOUT_CEILING_SECONDS, RetryPolicy
from ..service import (
    CompletionAdapter,
    CompletionLimiter,
    CompletionService,
    shared_limiter,
)
from . import anthropic_api, gemini_api, openai_compatible, openai_responses
from .anthropic_api import AnthropicAdapter
from .gemini_api import GeminiAdapter
from .openai_compatible import KISSKIAdapter
from .openai_responses import OpenAIAdapter

API_ADAPTERS: dict[str, Callable[..., CompletionAdapter]] = {
    "anthropic": AnthropicAdapter,
    "google": GeminiAdapter,
    "kisski": KISSKIAdapter,
    "openai": OpenAIAdapter,
}

ADAPTER_VERSIONS: dict[str, str] = {
    "anthropic": anthropic_api.ADAPTER_VERSION,
    "google": gemini_api.ADAPTER_VERSION,
    "kisski": openai_compatible.ADAPTER_VERSION,
    "openai": openai_responses.ADAPTER_VERSION,
}


def create_api_completion_service(
    provider: str,
    *,
    policy: RetryPolicy | None = None,
    limiter: CompletionLimiter | None = None,
    client_timeout_seconds: float = CLIENT_TIMEOUT_CEILING_SECONDS,
    wrap: Callable[[CompletionAdapter], CompletionAdapter] | None = None,
) -> CompletionService:
    """One API provider's service; callers never pick adapter classes.

    Without ``policy`` GTA applies its default for each request's provider, and
    without ``limiter`` every service on the running event loop shares one
    concurrency limiter. ``policy``, ``limiter`` and ``client_timeout_seconds``
    override GTA's transport defaults. ``wrap`` lets a caller put its own adapter
    (metering, access checks) around GTA's adapter; the service calls and closes
    the wrapper, which must delegate to the adapter it received.
    """
    factory = API_ADAPTERS.get(provider)
    if factory is None:
        raise InvalidRequestError(f"No API adapter for provider {provider!r}")
    adapter = factory(client_timeout_seconds=client_timeout_seconds)
    if limiter is None:
        try:
            limiter = shared_limiter()
        except RuntimeError:
            limiter = None  # no running loop: the service gets its own limiter
    return CompletionService(
        wrap(adapter) if wrap is not None else adapter,
        limiter=limiter,
        policy=policy,
    )


__all__ = [
    "ADAPTER_VERSIONS",
    "API_ADAPTERS",
    "AnthropicAdapter",
    "GeminiAdapter",
    "KISSKIAdapter",
    "OpenAIAdapter",
    "create_api_completion_service",
]
