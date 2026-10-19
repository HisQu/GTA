"""The latest known state of each route, so a caller can show it and fall back.

A state changes only on evidence about the route itself: a successful call, or
a failure that concerns the key, credits, rate or availability. Failures that
concern one request (invalid input, context too long, output limit, the caller's
own deadline, cancellation) leave the route's state unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Literal

from pydantic import Field

from ..errors import (
    AuthenticationError,
    DeadlineExceededError,
    InsufficientCreditsError,
    ProviderRequestTimeoutError,
    RateLimitedError,
    UnavailableError,
)
from ..models import ContractModel

RouteState = Literal["ok", "invalid_key", "insufficient_credits", "rate_limited", "unavailable"]


class RouteStatus(ContractModel):
    route_id: str = Field(min_length=1)
    state: RouteState
    # Seconds to wait from observed_at, where the provider stated it.
    retry_after_seconds: float | None = Field(default=None, ge=0)
    observed_at: str


def route_state_of(error: BaseException | None) -> tuple[RouteState, float | None] | None:
    """The route state an outcome shows, or None when it says nothing about the route."""
    if error is None:
        return "ok", None
    if isinstance(error, AuthenticationError):
        return "invalid_key", None
    if isinstance(error, InsufficientCreditsError):
        return "insufficient_credits", error.retry_after
    if isinstance(error, RateLimitedError):
        return "rate_limited", error.retry_after
    if isinstance(error, DeadlineExceededError):
        return None
    if isinstance(error, (UnavailableError, ProviderRequestTimeoutError)):
        return "unavailable", None
    return None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RouteStatusBoard:
    """In-memory latest status per route; one board per process or service."""

    def __init__(self, *, now: Callable[[], datetime] = utc_now) -> None:
        self._now = now
        self._latest: dict[str, RouteStatus] = {}

    def record(self, route_id: str, outcome: BaseException | None) -> RouteStatus | None:
        state = route_state_of(outcome)
        if state is None:
            return self._latest.get(route_id)
        status = RouteStatus(route_id=route_id, state=state[0], retry_after_seconds=state[1],
                             observed_at=self._now().isoformat())
        self._latest[route_id] = status
        return status

    def latest(self, route_id: str) -> RouteStatus | None:
        return self._latest.get(route_id)

    def snapshot(self) -> tuple[RouteStatus, ...]:
        return tuple(self._latest[route_id] for route_id in sorted(self._latest))


__all__ = ["RouteState", "RouteStatus", "RouteStatusBoard", "route_state_of", "utc_now"]
