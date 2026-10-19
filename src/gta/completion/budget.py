"""Provider-neutral output budgets: fit the requested output into the context window.

The cap for one request is ``min(configured cap, context window - measured prompt
- safety margin)``. A window or prompt size that nobody measured gives no
window-derived cap; GTA never guesses either value. A provider that rejects a
request for context overflow and reports its own measurements lets the service
refit the cap once, because the rejected request generated nothing.
"""

from __future__ import annotations

from typing import Literal

from .errors import ContextTooLongError
from .models import CompletionRequest, OutputBudget, OutputBudgetPolicy

__all__ = [
    "MIN_REFIT_OUTPUT_TOKENS",
    "OutputBudget",
    "OutputBudgetPolicy",
    "budgeted_request",
    "output_budget",
    "refit_after_overflow",
]

# Below this an overflow refit is not worth a second request (as in #21).
MIN_REFIT_OUTPUT_TOKENS = 512

def output_budget(
    *, configured_cap: int | None, context_window_tokens: int | None,
    prompt_tokens: int | None, safety_margin_tokens: int,
    measured_by_provider: bool = False,
) -> OutputBudget:
    """The cap to send. Raises ContextTooLongError when no output would fit."""
    room: int | None = None
    if context_window_tokens is not None and prompt_tokens is not None:
        room = context_window_tokens - prompt_tokens - safety_margin_tokens
        if room < 1:
            raise ContextTooLongError(
                "Prompt leaves no room for output in the context window",
                context_window_tokens=context_window_tokens, prompt_tokens=prompt_tokens,
            )
    source: Literal["configured", "context_window", "provider_overflow", "none"]
    if room is not None and (configured_cap is None or room < configured_cap):
        effective: int | None = room
        source = "provider_overflow" if measured_by_provider else "context_window"
    elif configured_cap is not None:
        effective, source = configured_cap, "configured"
    else:
        effective, source = None, "none"
    return OutputBudget(
        effective_cap=effective, configured_cap=configured_cap,
        context_window_tokens=context_window_tokens, prompt_tokens=prompt_tokens,
        safety_margin_tokens=safety_margin_tokens, source=source,
    )


def budgeted_request(request: CompletionRequest) -> tuple[CompletionRequest, OutputBudget | None]:
    """Apply the request's budget policy and return the request adapters receive.

    The returned request carries the effective cap and no policy, so per-turn
    prompt measurements never reach provider wire or session bindings.
    """
    policy = request.output_budget
    if policy is None:
        return request, None
    budget = output_budget(
        configured_cap=request.max_output_tokens,
        context_window_tokens=policy.context_window_tokens,
        prompt_tokens=policy.prompt_tokens,
        safety_margin_tokens=policy.safety_margin_tokens,
    )
    return request.model_copy(
        update={"max_output_tokens": budget.effective_cap, "output_budget": None},
    ), budget


def refit_after_overflow(
    request: CompletionRequest, error: ContextTooLongError, *,
    safety_margin_tokens: int = OutputBudgetPolicy().safety_margin_tokens,
) -> tuple[CompletionRequest, OutputBudget] | None:
    """A smaller cap from the provider's own measurements, if one would help.

    Only a request that set a cap is refitted, and only once the provider has
    reported both its window and its prompt count.
    """
    if (
        request.max_output_tokens is None
        or error.context_window_tokens is None
        or error.prompt_tokens is None
    ):
        return None
    try:
        budget = output_budget(
            configured_cap=request.max_output_tokens,
            context_window_tokens=error.context_window_tokens,
            prompt_tokens=error.prompt_tokens,
            safety_margin_tokens=safety_margin_tokens, measured_by_provider=True,
        )
    except ContextTooLongError:
        return None
    cap = budget.effective_cap
    if cap is None or cap >= request.max_output_tokens or cap < MIN_REFIT_OUTPUT_TOKENS:
        return None
    return request.model_copy(update={"max_output_tokens": cap}), budget
