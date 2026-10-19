"""Anthropic Messages API adapter; the SDK is an optional dependency.

Every request asks for automatic prompt caching (top-level ``cache_control``):
the cache breakpoint moves to the last cacheable block as the conversation grows.
Returned content blocks, thinking blocks with their signatures included, are kept
as provider state and replayed unchanged; see
https://platform.claude.com/docs/en/build-with-claude/prompt-caching.
"""

from __future__ import annotations

import importlib
from collections.abc import AsyncIterator, Callable
from typing import Any, cast

from ..errors import GTAProviderError, InvalidRequestError, UnavailableError
from ..events import (
    CompletionEvent,
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolCallEvent,
    closing_events,
    final_response,
)
from ..models import CompletionRequest, CompletionResponse, Message, ToolCall, Usage
from ..policy import CLIENT_TIMEOUT_CEILING_SECONDS
from ..runtime import completion_runtime_facts
from ..service import Credentials
from ._common import (
    client_timeout,
    close_provider_client,
    complete_tool_call,
    finished_response,
    json_arguments,
    native_state,
    parsed_tool_call,
    require_api,
    translate_error,
)

# Changes when this adapter's wire translation changes; capability probes are keyed on it.
ADAPTER_VERSION = "anthropic-messages/2"
DEFAULT_MAX_TOKENS = 4096
AUTOMATIC_CACHING = {"type": "ephemeral"}
# Stop reasons that mean the output ran out of room; such a response is billed.
LENGTH_LIMIT_REASONS = frozenset({"max_tokens", "model_context_window_exceeded"})


def _default_client(**kwargs: Any) -> Any:
    try:
        anthropic = importlib.import_module("anthropic")
    except ImportError as error:
        raise UnavailableError(
            "Install the optional Anthropic SDK for Anthropic API calls"
        ) from error
    return anthropic.AsyncAnthropic(**kwargs)


def _assistant_content(message: Message) -> list[dict[str, Any]]:
    if message.provider_state is not None:
        blocks = message.provider_state.data.get("content")
        if not isinstance(blocks, list) or not all(isinstance(block, dict) for block in blocks):
            raise InvalidRequestError("Invalid Anthropic response state")
        # Unchanged blocks keep thinking signatures valid and the cached prefix intact.
        return [dict(cast(dict[str, Any], block)) for block in blocks]
    content: list[dict[str, Any]] = []
    if message.content:
        content.append({"type": "text", "text": message.content})
    content.extend(
        {"type": "tool_use", "id": call.id, "name": call.name, "input": json_arguments(call.arguments)}
        for call in message.tool_calls
    )
    return content


def message_params(request: CompletionRequest) -> dict[str, Any]:
    """Tools, then system, then messages: the order of Anthropic's cache prefix."""
    system = "\n\n".join(
        message.content or ""
        for message in request.messages
        if message.role in ("system", "developer")
    )
    messages: list[dict[str, Any]] = []
    for message in request.messages:
        if message.role in ("system", "developer"):
            continue
        content: Any
        if message.role == "tool":
            content = [{"type": "tool_result", "tool_use_id": message.tool_call_id,
                        "content": message.content or ""}]
            role = "user"
        elif message.role == "assistant":
            content = _assistant_content(message)
            role = "assistant"
        else:
            content = message.content or ""
            role = "user"
        if messages and messages[-1]["role"] == role and isinstance(content, list):
            prior = messages[-1]["content"]
            if isinstance(prior, list):
                prior.extend(content)
                continue
        messages.append({"role": role, "content": content})
    if not messages or messages[0]["role"] != "user":
        raise InvalidRequestError("Anthropic messages require an initial user turn")
    params: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_output_tokens or DEFAULT_MAX_TOKENS,
        "cache_control": dict(AUTOMATIC_CACHING),
    }
    if request.tools:
        # `ToolDefinition.strict` is OpenAI's switch; this adapter ignores it.
        params["tools"] = [
            {"name": tool.name, "description": tool.description,
             "input_schema": json_arguments(tool.parameters)}
            for tool in request.tools
        ]
    if system:
        params["system"] = system
    params["messages"] = messages
    if request.temperature is not None:
        params["temperature"] = request.temperature
    return params


def message_usage(raw_usage: Any) -> Usage:
    """Anthropic's ``input_tokens`` excludes cache reads and writes; GTA's includes them."""
    if raw_usage is None:
        return Usage()
    base_input = getattr(raw_usage, "input_tokens", None)
    read = getattr(raw_usage, "cache_read_input_tokens", None)
    written = getattr(raw_usage, "cache_creation_input_tokens", None)
    total_input = (
        base_input + read + written
        if base_input is not None and read is not None and written is not None
        else None
    )
    return Usage(
        input_tokens=total_input,
        output_tokens=getattr(raw_usage, "output_tokens", None),
        cached_input_tokens=read,
        cache_write_input_tokens=written,
    )


def completed_response(raw: Any, request: CompletionRequest) -> CompletionResponse:
    """The assistant turn, or OutputLimitReachedError when it stopped at the cap."""
    stop_reason = getattr(raw, "stop_reason", None)
    length_limited = stop_reason in LENGTH_LIMIT_REASONS
    text = "".join(block.text for block in raw.content if block.type == "text")
    calls: list[ToolCall] = []
    for block in raw.content:
        if block.type == "tool_use":
            call = parsed_tool_call(block.id, block.name, block.input, length_limited=length_limited)
            if call is not None:
                calls.append(call)
    return finished_response(
        content=text, calls=tuple(calls),
        state=native_state(request, {"content": [
            block.model_dump(mode="json", exclude_none=True) for block in raw.content
        ]}),
        usage=message_usage(getattr(raw, "usage", None)),
        length_limited=length_limited, provider_reason=stop_reason,
        provider_model=getattr(raw, "model", None), request_id=getattr(raw, "id", None),
    )


class AnthropicAdapter:
    def __init__(
        self,
        *,
        native_tools: bool = False,
        client_factory: Callable[..., Any] = _default_client,
        client_timeout_seconds: float = CLIENT_TIMEOUT_CEILING_SECONDS,
    ) -> None:
        self.client_timeout_seconds = client_timeout(client_timeout_seconds)
        self.native_tools = native_tools
        self.client_factory = client_factory

    async def complete(
        self, request: CompletionRequest, credentials: Credentials | None
    ) -> CompletionResponse:
        return await final_response(self.stream(request, credentials))

    async def stream(
        self, request: CompletionRequest, credentials: Credentials | None
    ) -> AsyncIterator[CompletionEvent]:
        """Text and thinking deltas, complete tool calls, then usage and the response."""
        key = require_api(
            request, credentials, "anthropic", native_tools=self.native_tools
        )
        if credentials is not None and credentials.base_url:
            raise InvalidRequestError(
                "Anthropic API connection does not accept a custom base URL"
            )
        params = message_params(request)
        client = None
        try:
            client = self.client_factory(
                api_key=key, max_retries=0, timeout=self.client_timeout_seconds
            )
            # Leaving the stream's context closes the provider connection.
            async with client.messages.stream(**params) as events:
                async for event in events:
                    kind = getattr(event, "type", None)
                    if kind == "text" and event.text:
                        yield TextDeltaEvent(text=event.text)
                    elif kind == "thinking" and event.thinking:
                        yield ReasoningDeltaEvent(text=event.thinking)
                    elif kind == "content_block_stop" and event.content_block.type == "tool_use":
                        block = event.content_block
                        call = complete_tool_call(block.id, block.name, block.input)
                        if call is not None:
                            yield ToolCallEvent(call=call)
                raw = await events.get_final_message()
            response = completed_response(raw, request).model_copy(update={
                "runtime_facts": completion_runtime_facts(
                    self, sdk_name="anthropic" if self.client_factory is _default_client else None),
            })
            for closing in closing_events(response):
                yield closing
        except Exception as error:
            if isinstance(error, GTAProviderError):
                raise
            raise translate_error(
                error,
                provider=request.provider,
                model=request.model,
                timeout_seconds=self.client_timeout_seconds,
            ) from None
        finally:
            if client is not None:
                await close_provider_client(client)

    async def close(self) -> None:
        """No retained client exists between calls."""
