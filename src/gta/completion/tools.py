"""Text tool requests normalized to the same contract as native tool calls.

This module never executes tools. A malformed block receives one correction;
the supplied sender owns transport retries and the enclosing service deadline.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from pydantic import TypeAdapter, ValidationError

from .errors import InvalidRequestError
from .models import CompletionRequest, CompletionResponse, Message, ToolCall, Usage

_MARKER = "```gta-tools"
_CALLS = TypeAdapter(tuple[ToolCall, ...])


def _tool_block(calls: tuple[ToolCall, ...]) -> str:
    return f"{_MARKER}\n{_CALLS.dump_json(calls).decode('utf-8')}\n```"


def _text_message(message: Message) -> Message:
    if message.tool_calls:
        return Message(
            role="assistant",
            content=f"{message.content or ''}\n{_tool_block(message.tool_calls)}",
        )
    if message.role == "tool":
        return Message(
            role="user",
            content=f"Tool result for {message.tool_call_id}:\n{message.content or ''}",
        )
    return message.model_copy(update={"provider_state": None})


def render_emulated_request(request: CompletionRequest) -> CompletionRequest:
    definitions = json.dumps(
        # `strict` is a provider switch, not part of the schema the model reads.
        [tool.model_dump(mode="json", exclude={"strict"}) for tool in request.tools],
        ensure_ascii=False,
    )
    instruction = Message(
        role="system",
        content=(
            "Available tools (JSON Schema):\n" + definitions + "\n"
            "Answer normally if no tool is needed. To request tools, include exactly "
            "one fenced gta-tools block containing a nonempty JSON array of objects "
            "with id (unique string), name (an available tool), and arguments (object). "
            "Do not execute tools yourself. Tool results will be returned by the caller."
        ),
    )
    # Full transcript remains sufficient; an old native session cannot be reused
    # for this changed transport representation.
    return request.model_copy(
        update={
            "messages": (
                instruction,
                *(_text_message(message) for message in request.messages),
            ),
            "tools": (),
            "tool_mode": "native",
            "session": None,
            "session_context": None,
        }
    )


def parse_emulated_response(
    response: CompletionResponse,
    request: CompletionRequest,
) -> CompletionResponse:
    text = response.message.content or ""
    if response.message.tool_calls:
        raise InvalidRequestError("Unexpected native tools in an emulated response.")
    if _MARKER not in text:
        return response.model_copy(
            update={
                "session": None,
                "message": response.message.model_copy(update={"provider_state": None}),
            }
        )
    if text.count(_MARKER) != 1:
        raise InvalidRequestError("Expected one gta-tools block.")
    prefix, _, remainder = text.partition(_MARKER)
    payload, closing, suffix = remainder.partition("```")
    if not closing:
        raise InvalidRequestError("Unclosed gta-tools block.")
    try:
        calls = _CALLS.validate_json(payload.strip())
    except ValidationError:
        raise InvalidRequestError("Invalid gta-tools JSON array.") from None
    available = {tool.name for tool in request.tools}
    previous_ids = {
        call.id for message in request.messages for call in message.tool_calls
    }
    if (
        not calls
        or len({call.id for call in calls}) != len(calls)
        or any(call.name not in available or call.id in previous_ids for call in calls)
    ):
        raise InvalidRequestError("Tool names must be available and call IDs unique.")
    return response.model_copy(
        update={
            "message": Message(
                role="assistant",
                content=(prefix + suffix).strip() or None,
                tool_calls=calls,
            ),
            "finish_reason": "tool_calls",
            "session": None,
        }
    )


def _sum_usage(first: Usage, second: Usage) -> Usage:
    def total(name: str) -> int | None:
        left, right = getattr(first, name), getattr(second, name)
        return None if left is None or right is None else int(left + right)

    return Usage(**{name: total(name) for name in Usage.model_fields})


async def complete_emulated(
    request: CompletionRequest,
    send: Callable[[CompletionRequest], Awaitable[CompletionResponse]],
) -> CompletionResponse:
    prepared = render_emulated_request(request)
    first = await send(prepared)
    try:
        return parse_emulated_response(first, request)
    except InvalidRequestError:
        correction = prepared.model_copy(
            update={
                "messages": (
                    *prepared.messages,
                    _text_message(first.message),
                    Message(
                        role="user",
                        content=(
                            "The tool block was invalid. Return one valid gta-tools JSON array "
                            "using only the available tool names and new, unique call IDs; "
                            "or answer normally without a tool block."
                        ),
                    ),
                ),
            }
        )
        second = await send(correction)
        parsed = parse_emulated_response(second, request)
        return parsed.model_copy(
            update={"usage": _sum_usage(first.usage, second.usage)}
        )
