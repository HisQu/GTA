"""``completion.tool_loop``: one model with an MCP server's tools, until it answers.

The caller gives the messages so far, the route, an MCP server with a bearer token and
the tool names the model may use. The loop lists those tools, calls the model, runs
every tool call it asks for against the MCP server, appends each result as a ``tool``
message, and calls the model again, until it answers without tool calls or reaches
``maximum_tool_rounds``. At the limit every requested call still gets an answer, so the
history stays valid for the caller's next turn. A response cut off at its output limit
ends the loop with ``max_tokens`` and its partial text. Callers keep the history; the
loop keeps no state between requests.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from pydantic import JsonValue

from gta.completion.errors import GTAProviderError, OutputLimitReachedError
from gta.completion.events import CompletionEvent, ResponseEvent, close_events
from gta.completion.models import (
    CompletionRequest,
    CompletionResponse,
    Message,
    ToolMode,
    Usage,
)

from .contract import ToolLoopResult, ToolLoopStopReason
from .mcp_client import McpClient

ROUND_LIMIT_ANSWER = "Not run: the turn reached its tool round limit."

StreamOpener = Callable[[CompletionRequest], AsyncIterator[CompletionEvent]]
ToolCallFinished = Callable[[str, str, bool], None]
"""Told the call ID, the tool name and whether the tool reported an error."""


class ToolLoopFailedError(GTAProviderError):
    """A failure inside the loop, with the usage of the model calls that ran before it."""

    def __init__(self, cause: GTAProviderError, usage: tuple[Usage, ...]) -> None:
        self.cause = cause
        self.usage = usage
        self.code = cause.code
        super().__init__(str(cause))


@dataclass
class _Run:
    messages: list[Message] = field(default_factory=list)
    usage: list[Usage] = field(default_factory=list)


async def run_tool_loop(
    request: CompletionRequest,
    tools: McpClient,
    *,
    allowed_tools: tuple[str, ...],
    maximum_tool_rounds: int,
    tool_mode: ToolMode,
    open_stream: StreamOpener,
    on_event: Callable[[CompletionEvent], None],
    on_tool_result: ToolCallFinished,
) -> ToolLoopResult:
    """Run the loop; ``open_stream`` streams one completion of the route."""
    run = _Run()
    try:
        definitions = await tools.list_tools(allowed_tools) if allowed_tools else ()
        base = request.model_copy(update={"tools": definitions,
                                          "tool_mode": tool_mode if definitions else "native"})
        for round_number in range(maximum_tool_rounds + 1):
            outcome = await _complete(base.model_copy(update={"messages": (*request.messages, *run.messages)}),
                                      open_stream, on_event)
            if isinstance(outcome, OutputLimitReachedError):
                run.usage.append(outcome.usage)
                if outcome.partial is not None and outcome.partial.message.content:
                    run.messages.append(Message(role="assistant", content=outcome.partial.message.content))
                return _result(run, "max_tokens")
            run.usage.append(outcome.usage)
            message = outcome.message
            run.messages.append(message)
            if not message.tool_calls:
                return _result(run, "end_turn")
            if round_number == maximum_tool_rounds:
                run.messages.extend(Message(role="tool", tool_call_id=call.id, content=ROUND_LIMIT_ANSWER)
                                    for call in message.tool_calls)
                return _result(run, "max_tool_rounds")
            for call in message.tool_calls:
                await _run_call(call.id, call.name, call.arguments, tools, allowed_tools, run, on_tool_result)
    except GTAProviderError as error:
        if isinstance(error, ToolLoopFailedError):
            raise
        raise ToolLoopFailedError(error, tuple(run.usage)) from None
    raise AssertionError("The loop ends inside its last round")


async def _run_call(
    call_id: str, name: str, arguments: dict[str, JsonValue], tools: McpClient, allowed: tuple[str, ...],
    run: _Run,
    on_tool_result: ToolCallFinished,
) -> None:
    if name in allowed:
        text, is_error = await tools.call_tool(name, arguments)
    else:
        text, is_error = f"No tool is named {name!r}.", True
    content = f"The tool reported an error:\n{text}" if is_error else text
    run.messages.append(Message(role="tool", tool_call_id=call_id, content=content or "(no output)"))
    on_tool_result(call_id, name, is_error)


async def _complete(
    request: CompletionRequest, open_stream: StreamOpener, on_event: Callable[[CompletionEvent], None],
) -> CompletionResponse | OutputLimitReachedError:
    events = open_stream(request)
    try:
        async for event in events:
            if isinstance(event, ResponseEvent):
                return event.response
            on_event(event)
    except OutputLimitReachedError as error:
        return error
    finally:
        await close_events(events)
    raise GTAProviderError("Stream ended without a response")


def _result(run: _Run, stop_reason: ToolLoopStopReason) -> ToolLoopResult:
    return ToolLoopResult(messages=tuple(run.messages), stop_reason=stop_reason, usage=tuple(run.usage))


__all__ = ["ROUND_LIMIT_ANSWER", "ToolCallFinished", "ToolLoopFailedError", "run_tool_loop"]
