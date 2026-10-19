"""Typed streaming events: deltas while a response forms, then the response itself.

A stream yields any number of text and reasoning deltas and complete tool calls,
then exactly one ``usage`` and one ``response`` event, in that order. Concatenated
text deltas equal the final message content. Failures are raised from the stream,
not sent as events; a response cut off at the output limit raises
OutputLimitReachedError after its deltas.
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator
from typing import Annotated, Literal, Union

from pydantic import Field, TypeAdapter

from .errors import InvalidRequestError
from .models import CompletionResponse, ContractModel, ToolCall, Usage


class TextDeltaEvent(ContractModel):
    type: Literal["text_delta"] = "text_delta"
    text: str = Field(min_length=1)


class ReasoningDeltaEvent(ContractModel):
    """Reasoning text where the provider exposes it, such as a reasoning summary."""

    type: Literal["reasoning_delta"] = "reasoning_delta"
    text: str = Field(min_length=1)


class ToolCallEvent(ContractModel):
    """A tool call whose arguments are complete; GTA never executes it."""

    type: Literal["tool_call"] = "tool_call"
    call: ToolCall


class UsageEvent(ContractModel):
    type: Literal["usage"] = "usage"
    usage: Usage


class ResponseEvent(ContractModel):
    type: Literal["response"] = "response"
    response: CompletionResponse


CompletionEvent = Annotated[
    Union[TextDeltaEvent, ReasoningDeltaEvent, ToolCallEvent, UsageEvent, ResponseEvent],
    Field(discriminator="type"),
]
COMPLETION_EVENT: TypeAdapter[CompletionEvent] = TypeAdapter(CompletionEvent)


def events_from_response(response: CompletionResponse) -> list[CompletionEvent]:
    """The events of a response that arrived whole, for adapters that cannot stream."""
    events: list[CompletionEvent] = []
    if response.message.content:
        events.append(TextDeltaEvent(text=response.message.content))
    events.extend(ToolCallEvent(call=call) for call in response.message.tool_calls)
    events.append(UsageEvent(usage=response.usage))
    events.append(ResponseEvent(response=response))
    return events


def closing_events(
    response: CompletionResponse,
) -> tuple[UsageEvent, ResponseEvent]:
    return UsageEvent(usage=response.usage), ResponseEvent(response=response)


async def close_events(events: AsyncIterator[object]) -> None:
    """Close a stream early; for an adapter this closes the provider stream."""
    close = getattr(events, "aclose", None) or getattr(events, "close", None)
    if close is not None:
        result = close()
        if inspect.isawaitable(result):
            await result


async def final_response(events: AsyncIterator[CompletionEvent]) -> CompletionResponse:
    """Drain a stream and return its response; the stream is closed either way."""
    response: CompletionResponse | None = None
    try:
        async for event in events:
            if isinstance(event, ResponseEvent):
                response = event.response
    finally:
        await close_events(events)
    if response is None:
        raise InvalidRequestError("Completion stream ended without a response")
    return response


__all__ = [
    "COMPLETION_EVENT",
    "CompletionEvent",
    "ReasoningDeltaEvent",
    "ResponseEvent",
    "TextDeltaEvent",
    "ToolCallEvent",
    "UsageEvent",
    "close_events",
    "closing_events",
    "events_from_response",
    "final_response",
]
