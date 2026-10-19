"""Small async completion boundary with shared limits and bounded retries."""

from __future__ import annotations

import asyncio
import weakref
from dataclasses import dataclass
from typing import Protocol

from typing_extensions import Self

from .budget import budgeted_request, refit_after_overflow
from .errors import (
    ContextTooLongError,
    DeadlineExceededError,
    InvalidRequestError,
    OutputLimitReachedError,
    ProviderRequestTimeoutError,
    RateLimitedError,
    UnavailableError,
)
from .models import (
    CompletionRequest,
    CompletionResponse,
    OutputBudget,
    OutputBudgetPolicy,
)
from .policy import RetryPolicy, default_retry_policy, validate_deadline

__all__ = [
    "CompletionAdapter",
    "CompletionLimiter",
    "CompletionService",
    "Credentials",
    "RetryPolicy",
    "shared_limiter",
]


@dataclass(frozen=True, slots=True, repr=False)
class Credentials:
    api_key: str | None = None
    base_url: str | None = None

    def __repr__(self) -> str:
        return "Credentials(<redacted>)"


class CompletionAdapter(Protocol):
    async def complete(
        self, request: CompletionRequest, credentials: Credentials | None
    ) -> CompletionResponse: ...
    async def close(self) -> None: ...


class CompletionLimiter:
    """Explicitly shared per-loop limiter, keyed by provider and raw model id."""

    def __init__(self, default_limit: int = 8) -> None:
        if type(default_limit) is not int or default_limit < 1:
            raise ValueError("default_limit must be positive")
        self.default_limit = default_limit
        self._loop: asyncio.AbstractEventLoop | None = None
        self._semaphores: dict[tuple[str, str], asyncio.Semaphore] = {}

    def semaphore(self, provider: str, model: str) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("CompletionLimiter cannot be shared across event loops")
        key = (provider, model)
        if key not in self._semaphores:
            self._semaphores[key] = asyncio.Semaphore(self.default_limit)
        return self._semaphores[key]


_SHARED_LIMITERS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, CompletionLimiter
] = weakref.WeakKeyDictionary()


def shared_limiter() -> CompletionLimiter:
    """The one limiter all services share on the running event loop.

    Concurrent runs then share each provider's and model's concurrency cap.
    """
    loop = asyncio.get_running_loop()
    limiter = _SHARED_LIMITERS.get(loop)
    if limiter is None:
        limiter = _SHARED_LIMITERS[loop] = CompletionLimiter()
    return limiter


class CompletionService:
    def __init__(
        self,
        adapter: CompletionAdapter,
        *,
        limiter: CompletionLimiter | None = None,
        policy: RetryPolicy | None = None,
    ) -> None:
        self.adapter = adapter
        self.limiter = limiter if limiter is not None else CompletionLimiter()
        # None means GTA's default for each request's provider and connection mode.
        self.policy = policy
        self._closed = False

    def policy_for(self, request: CompletionRequest) -> RetryPolicy:
        """The explicit override, or GTA's default for this request."""
        if self.policy is not None:
            return self.policy
        return default_retry_policy(request.provider, request.connection_mode)

    async def complete(
        self,
        request: CompletionRequest,
        credentials: Credentials | None = None,
        *,
        deadline_seconds: float | None = None,
    ) -> CompletionResponse:
        """Complete within GTA's policy and, if given, the caller's own deadline."""
        if self._closed:
            raise RuntimeError("CompletionService is closed")
        if not isinstance(request, CompletionRequest):
            raise TypeError("request must be CompletionRequest")
        validate_deadline(deadline_seconds)
        margin = (request.output_budget or OutputBudgetPolicy()).safety_margin_tokens
        # A prompt that leaves no room for output fails here, before any provider call.
        request, budget = budgeted_request(request)
        policy = self.policy_for(request)
        total = policy.timeout_seconds
        caller_bound = deadline_seconds is not None and deadline_seconds < total
        if deadline_seconds is not None:
            total = min(total, deadline_seconds)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + total

        def timed_out() -> ProviderRequestTimeoutError:
            error = DeadlineExceededError if caller_bound else ProviderRequestTimeoutError
            return error(
                provider=request.provider, model=request.model, timeout_seconds=total
            )

        async def attempt(candidate_request: CompletionRequest) -> CompletionResponse:
            limit = policy.request_timeout_seconds
            if limit is None or deadline - loop.time() <= limit:
                return await self.adapter.complete(candidate_request, credentials)
            try:
                return await asyncio.wait_for(
                    self.adapter.complete(candidate_request, credentials), limit
                )
            except asyncio.TimeoutError as error:
                raise ProviderRequestTimeoutError(
                    provider=request.provider,
                    model=request.model,
                    timeout_seconds=limit,
                ) from error

        async def run(
            candidate_request: CompletionRequest = request,
        ) -> CompletionResponse:
            delay = policy.initial_delay_seconds
            applied: OutputBudget | None = budget
            refitted = False
            for number in range(policy.max_attempts):
                try:
                    async with self.limiter.semaphore(
                        candidate_request.provider, candidate_request.model
                    ):
                        response = await attempt(candidate_request)
                    if not isinstance(response, CompletionResponse):
                        raise InvalidRequestError(
                            "Adapter must return CompletionResponse"
                        )
                    if response.session is not None and (
                        response.session.provider,
                        response.session.model,
                        response.session.connection_mode,
                    ) != (
                        candidate_request.provider,
                        candidate_request.model,
                        candidate_request.connection_mode,
                    ):
                        raise InvalidRequestError(
                            "Response session identity does not match request"
                        )
                    state = response.message.provider_state
                    if state is not None and (
                        state.provider,
                        state.model,
                        state.connection_mode,
                    ) != (
                        candidate_request.provider,
                        candidate_request.model,
                        candidate_request.connection_mode,
                    ):
                        raise InvalidRequestError(
                            "Response message state identity does not match request"
                        )
                    if applied is not None:
                        response = response.model_copy(update={"output_budget": applied})
                    return response
                except OutputLimitReachedError as error:
                    # Billed output: never retried; the caller decides what to do next.
                    error.output_budget = applied
                    raise
                except ContextTooLongError as error:
                    # The provider rejected the request before generating, so one
                    # refit from its own measurements cannot bill twice.
                    refit = None if refitted else refit_after_overflow(
                        candidate_request, error, safety_margin_tokens=margin,
                    )
                    if refit is None or number + 1 == policy.max_attempts:
                        raise
                    candidate_request, applied = refit
                    refitted = True
                except (RateLimitedError, UnavailableError) as error:
                    if number + 1 == policy.max_attempts:
                        raise
                    wait = (
                        error.retry_after
                        if isinstance(error, RateLimitedError)
                        and error.retry_after is not None
                        else min(delay, policy.max_delay_seconds)
                    )
                    if wait > deadline - loop.time():
                        raise
                    await asyncio.sleep(wait)
                    delay = min(delay * 2, policy.max_delay_seconds)
            raise AssertionError("Unreachable retry state")

        try:
            if request.tools and request.tool_mode == "emulated":
                from .tools import complete_emulated

                operation = complete_emulated(request, run)
            else:
                operation = run()
            return await asyncio.wait_for(operation, total)
        except asyncio.TimeoutError as error:
            raise timed_out() from error

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self.adapter.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()
