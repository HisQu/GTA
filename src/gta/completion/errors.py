"""Normalized provider errors; adapters translate SDK exceptions here."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from gta.provider_errors import GTAProviderError, ProviderRequestTimeoutError

if TYPE_CHECKING:
    from .models import CompletionResponse, OutputBudget, Usage


class AuthenticationError(GTAProviderError):
    code = "authentication"


class InvalidRequestError(GTAProviderError):
    code = "invalid_request"


class ContextTooLongError(InvalidRequestError):
    """The prompt and requested output do not fit the model's context window.

    Where the provider reported them, ``context_window_tokens`` and
    ``prompt_tokens`` are its own measurements; otherwise they are None.
    """

    code = "context_too_long"

    def __init__(
        self, message: str = "Provider context limit exceeded", *,
        context_window_tokens: int | None = None, prompt_tokens: int | None = None,
    ) -> None:
        self.context_window_tokens = context_window_tokens
        self.prompt_tokens = prompt_tokens
        super().__init__(message)


class DeadlineExceededError(ProviderRequestTimeoutError):
    """The caller's own deadline ended the call before the provider answered."""

    code = "deadline_exceeded"


class UnavailableError(GTAProviderError):
    code = "unavailable"


class ProviderCleanupError(GTAProviderError):
    """The call may have succeeded; retrying it could bill twice."""

    code = "provider_cleanup"


class OutputLimitReachedError(GTAProviderError):
    """The response stopped at the output token limit.

    The provider has billed it, so GTA never retries it. ``partial`` holds the
    output received (complete tool calls only), or None when nothing usable came
    back; ``usage`` is always the provider's reported usage. ``provider_reason``
    is the provider's own stop value, such as ``max_output_tokens``.
    """

    code = "output_limit"

    def __init__(
        self, *, partial: CompletionResponse | None, usage: Usage, provider_reason: str,
        output_budget: OutputBudget | None = None,
    ) -> None:
        self.partial = partial
        self.usage = usage
        self.provider_reason = provider_reason
        self.output_budget = output_budget
        super().__init__("Response stopped at the output token limit")


class InsufficientCreditsError(GTAProviderError):
    """The route has run out of credits, spend limit or quota.

    Retrying will not help until the account changes or the quota resets;
    ``retry_after`` is the reset time where the provider states it.
    """

    code = "insufficient_credits"

    def __init__(
        self, message: str = "Provider credits or quota exhausted", *, retry_after: float | None = None,
    ) -> None:
        self.retry_after = retry_after
        super().__init__(message)


class RateLimitedError(GTAProviderError):
    code = "rate_limited"

    def __init__(
        self, message: str = "Rate limited", *, retry_after: float | None = None
    ) -> None:
        if retry_after is not None and (
            isinstance(retry_after, bool)
            or not isinstance(retry_after, (int, float))
            or not math.isfinite(retry_after)
            or retry_after < 0
        ):
            raise ValueError("retry_after must be non-negative")
        self.retry_after = retry_after
        super().__init__(message)


__all__ = [
    "AuthenticationError",
    "ContextTooLongError",
    "GTAProviderError",
    "InsufficientCreditsError",
    "InvalidRequestError",
    "OutputLimitReachedError",
    "ProviderCleanupError",
    "ProviderRequestTimeoutError",
    "RateLimitedError",
    "UnavailableError",
]
