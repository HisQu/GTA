"""Small async completion boundary with shared limits and bounded retries."""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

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
from .events import (
    CompletionEvent,
    ResponseEvent,
    close_events,
    events_from_response,
    final_response,
)
from .models import (
    CompletionRequest,
    CompletionResponse,
    OutputBudget,
    OutputBudgetPolicy,
)
from .policy import RetryPolicy, default_retry_policy, validate_deadline
from .streaming import CancelAfter, relay

if TYPE_CHECKING:
    from .discovery.status import RouteStatusBoard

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


@dataclass(frozen=True, slots=True)
class _Call:
    """What every attempt of one service call shares."""

    request: CompletionRequest
    credentials: Credentials | None
    policy: RetryPolicy
    deadline: float
    budget: OutputBudget | None
    margin: int


def _checked(
    response: CompletionResponse, request: CompletionRequest, budget: OutputBudget | None,
) -> CompletionResponse:
    """Reject provider state bound to another identity; attach the applied budget."""
    identity = (request.provider, request.model, request.connection_mode)
    if response.session is not None and (
        response.session.provider, response.session.model, response.session.connection_mode,
    ) != identity:
        raise InvalidRequestError("Response session identity does not match request")
    state = response.message.provider_state
    if state is not None and (state.provider, state.model, state.connection_mode) != identity:
        raise InvalidRequestError("Response message state identity does not match request")
    if budget is not None:
        response = response.model_copy(update={"output_budget": budget})
    return response


class CompletionService:
    def __init__(
        self,
        adapter: CompletionAdapter,
        *,
        limiter: CompletionLimiter | None = None,
        policy: RetryPolicy | None = None,
        status: RouteStatusBoard | None = None,
    ) -> None:
        self.adapter = adapter
        # Calls that name a route_id record their outcome here.
        self.status = status
        self.limiter = limiter if limiter is not None else CompletionLimiter()
        # None means GTA's default for each request's provider and connection mode.
        self.policy = policy
        self._closed = False

    def policy_for(self, request: CompletionRequest) -> RetryPolicy:
        """The explicit override, or GTA's default for this request."""
        if self.policy is not None:
            return self.policy
        return default_retry_policy(request.provider, request.connection_mode)

    def stream(
        self,
        request: CompletionRequest,
        credentials: Credentials | None = None,
        *,
        deadline_seconds: float | None = None,
        route_id: str | None = None,
    ) -> AsyncIterator[CompletionEvent]:
        """Stream one completion's events within GTA's policy and the caller's deadline.

        Read the events, then close the stream (``aclose``) or read it to the end;
        closing it early or cancelling the reader closes the provider stream. A call
        is retried only before its first event; after that a failure is raised.
        With ``route_id`` and a status board, the call's outcome updates that route.
        """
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
        call = _Call(request=request, credentials=credentials, policy=policy,
                     deadline=asyncio.get_running_loop().time() + total,
                     budget=budget, margin=margin)

        async def produce(emit: Callable[[CompletionEvent], Awaitable[None]]) -> None:
            try:
                await produce_events(emit)
            except BaseException as error:
                if self.status is not None and route_id is not None:
                    self.status.record(route_id, error)
                raise
            if self.status is not None and route_id is not None:
                self.status.record(route_id, None)

        async def produce_events(emit: Callable[[CompletionEvent], Awaitable[None]]) -> None:
            try:
                with CancelAfter(call.deadline):
                    if request.tools and request.tool_mode == "emulated":
                        from .tools import complete_emulated

                        response = await complete_emulated(
                            request,
                            lambda candidate: final_response(self._attempts(call, candidate)),
                        )
                        for event in events_from_response(response):
                            await emit(event)
                    else:
                        async for event in self._attempts(call, request):
                            await emit(event)
            except TimeoutError as error:
                kind = DeadlineExceededError if caller_bound else ProviderRequestTimeoutError
                raise kind(provider=request.provider, model=request.model,
                           timeout_seconds=total) from error

        return relay(produce)

    async def complete(
        self,
        request: CompletionRequest,
        credentials: Credentials | None = None,
        *,
        deadline_seconds: float | None = None,
        route_id: str | None = None,
    ) -> CompletionResponse:
        """Complete within GTA's policy and, if given, the caller's own deadline."""
        return await final_response(self.stream(
            request, credentials, deadline_seconds=deadline_seconds, route_id=route_id))

    def _adapter_events(
        self, request: CompletionRequest, credentials: Credentials | None,
    ) -> AsyncIterator[CompletionEvent]:
        streaming = getattr(self.adapter, "stream", None)
        if streaming is not None:
            return cast(AsyncIterator[CompletionEvent], streaming(request, credentials))

        async def whole() -> AsyncIterator[CompletionEvent]:
            response = await self.adapter.complete(request, credentials)
            if not isinstance(response, CompletionResponse):
                raise InvalidRequestError("Adapter must return CompletionResponse")
            for event in events_from_response(response):
                yield event

        return whole()

    async def _attempts(
        self, call: _Call, request: CompletionRequest,
    ) -> AsyncIterator[CompletionEvent]:
        """One request's events, with retries before its first event and one refit."""
        loop = asyncio.get_running_loop()
        policy = call.policy
        delay = policy.initial_delay_seconds
        applied: OutputBudget | None = call.budget
        refitted = False
        candidate = request
        for number in range(policy.max_attempts):
            started = False
            limit = policy.request_timeout_seconds
            attempt_deadline = (
                loop.time() + limit
                if limit is not None and call.deadline - loop.time() > limit else None
            )
            try:
                async with self.limiter.semaphore(candidate.provider, candidate.model):
                    events = self._adapter_events(candidate, call.credentials)
                    try:
                        with CancelAfter(attempt_deadline):
                            async for event in events:
                                if isinstance(event, ResponseEvent):
                                    event = ResponseEvent(response=_checked(
                                        event.response, candidate, applied))
                                started = True
                                yield event
                    except TimeoutError as error:
                        raise ProviderRequestTimeoutError(
                            provider=request.provider, model=request.model,
                            timeout_seconds=cast(float, limit),
                        ) from error
                    finally:
                        await close_events(events)
                return
            except OutputLimitReachedError as error:
                # Billed output: never retried; the caller decides what to do next.
                error.output_budget = applied
                raise
            except ContextTooLongError as error:
                # The provider rejected the request before generating, so one
                # refit from its own measurements cannot bill twice.
                refit = None if refitted or started else refit_after_overflow(
                    candidate, error, safety_margin_tokens=call.margin,
                )
                if refit is None or number + 1 == policy.max_attempts:
                    raise
                candidate, applied = refit
                refitted = True
            except (RateLimitedError, UnavailableError) as error:
                if started or number + 1 == policy.max_attempts:
                    raise
                wait = (
                    error.retry_after
                    if isinstance(error, RateLimitedError) and error.retry_after is not None
                    else min(delay, policy.max_delay_seconds)
                )
                if wait > call.deadline - loop.time():
                    raise
                await asyncio.sleep(wait)
                delay = min(delay * 2, policy.max_delay_seconds)
        raise AssertionError("Unreachable retry state")

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self.adapter.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()
