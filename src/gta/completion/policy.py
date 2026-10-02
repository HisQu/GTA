"""GTA's transport policy: provider defaults that callers may override.

GTA owns how long a provider call may take, how often a transient failure is
retried and how calls are spaced. Callers state their own budget by passing a
deadline to ``CompletionService.complete``; they may pass an explicit
``RetryPolicy`` to override these defaults, but need not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from gta.model_definitions import (
    DEFAULT_KISSKI_TIMEOUT_SECONDS,
    get_kisski_timeout_seconds,
)

# Per-attempt limits for API providers. Reasoning models and long structured outputs
# routinely take minutes; KISSKI's limit stays configurable through
# KISSKI_TIMEOUT_SECONDS (default 360 s), as in the earlier ChatAPI path.
API_REQUEST_TIMEOUT_SECONDS: dict[str, float] = {
    "openai": 300.0,
    "anthropic": 300.0,
    "google": 300.0,
}
# Unknown providers and non-API modes keep their own adapter deadlines inside this.
FALLBACK_TIMEOUT_SECONDS = 600.0
# SDK clients get a ceiling only; the service enforces the effective per-attempt limit.
CLIENT_TIMEOUT_CEILING_SECONDS = 3600.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_INITIAL_DELAY_SECONDS = 0.25
DEFAULT_MAX_DELAY_SECONDS = 4.0


def _positive(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Attempts, total time, backoff and an optional per-attempt limit."""

    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    timeout_seconds: float = FALLBACK_TIMEOUT_SECONDS
    initial_delay_seconds: float = DEFAULT_INITIAL_DELAY_SECONDS
    max_delay_seconds: float = DEFAULT_MAX_DELAY_SECONDS
    request_timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if (
            type(self.max_attempts) is not int
            or self.max_attempts < 1
            or not _positive(self.timeout_seconds)
        ):
            raise ValueError("Retry attempts and timeout must be positive")
        if self.request_timeout_seconds is not None and not _positive(
            self.request_timeout_seconds
        ):
            raise ValueError("Request timeout must be positive and finite")
        if any(
            not isinstance(v, (int, float))
            or isinstance(v, bool)
            or not math.isfinite(v)
            or v < 0
            for v in (self.initial_delay_seconds, self.max_delay_seconds)
        ):
            raise ValueError("Retry delays must be non-negative")


def request_timeout_seconds(provider: str) -> float | None:
    """GTA's per-attempt limit for an API provider; None when GTA has no default."""
    if provider == "kisski":
        configured = get_kisski_timeout_seconds()
        return configured if _positive(configured) else DEFAULT_KISSKI_TIMEOUT_SECONDS
    return API_REQUEST_TIMEOUT_SECONDS.get(provider)


def default_retry_policy(provider: str, connection_mode: str = "api") -> RetryPolicy:
    """The policy GTA applies when the caller passes none."""
    if connection_mode != "api":
        return RetryPolicy()
    request = request_timeout_seconds(provider)
    if request is None:
        return RetryPolicy()
    # Room for a retry after a quick transient failure; timeouts are not retried.
    return RetryPolicy(timeout_seconds=2 * request, request_timeout_seconds=request)


def validate_deadline(deadline_seconds: float | None) -> None:
    if deadline_seconds is not None and not _positive(deadline_seconds):
        raise ValueError("deadline_seconds must be positive and finite")
