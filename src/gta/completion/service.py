"""Small async completion boundary with shared limits and bounded retries."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Protocol

from typing_extensions import Self

from .errors import (
    InvalidRequestError,
    ProviderRequestTimeoutError,
    RateLimitedError,
    UnavailableError,
)
from .models import CompletionRequest, CompletionResponse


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


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    timeout_seconds: float = 60.0
    initial_delay_seconds: float = 0.25
    max_delay_seconds: float = 4.0

    def __post_init__(self) -> None:
        if (
            type(self.max_attempts) is not int
            or self.max_attempts < 1
            or not isinstance(self.timeout_seconds, (int, float))
            or isinstance(self.timeout_seconds, bool)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("Retry attempts and timeout must be positive")
        if any(
            not isinstance(v, (int, float))
            or isinstance(v, bool)
            or not math.isfinite(v)
            or v < 0
            for v in (self.initial_delay_seconds, self.max_delay_seconds)
        ):
            raise ValueError("Retry delays must be non-negative")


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
        self.policy = policy if policy is not None else RetryPolicy()
        self._closed = False

    async def complete(
        self, request: CompletionRequest, credentials: Credentials | None = None
    ) -> CompletionResponse:
        if self._closed:
            raise RuntimeError("CompletionService is closed")
        if not isinstance(request, CompletionRequest):
            raise TypeError("request must be CompletionRequest")

        deadline = asyncio.get_running_loop().time() + self.policy.timeout_seconds

        async def run(
            candidate_request: CompletionRequest = request,
        ) -> CompletionResponse:
            delay = self.policy.initial_delay_seconds
            for attempt in range(self.policy.max_attempts):
                try:
                    async with self.limiter.semaphore(
                        candidate_request.provider, candidate_request.model
                    ):
                        response = await self.adapter.complete(
                            candidate_request, credentials
                        )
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
                    return response
                except (RateLimitedError, UnavailableError) as error:
                    if attempt + 1 == self.policy.max_attempts:
                        raise
                    wait = (
                        error.retry_after
                        if isinstance(error, RateLimitedError)
                        and error.retry_after is not None
                        else min(delay, self.policy.max_delay_seconds)
                    )
                    if wait > deadline - asyncio.get_running_loop().time():
                        raise
                    await asyncio.sleep(wait)
                    delay = min(delay * 2, self.policy.max_delay_seconds)
            raise AssertionError("Unreachable retry state")

        try:
            if request.tools and request.tool_mode == "emulated":
                from .tools import complete_emulated

                operation = complete_emulated(request, run)
            else:
                operation = run()
            return await asyncio.wait_for(operation, self.policy.timeout_seconds)
        except asyncio.TimeoutError as error:
            raise ProviderRequestTimeoutError(
                provider=request.provider,
                model=request.model,
                timeout_seconds=self.policy.timeout_seconds,
            ) from error

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self.adapter.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()
