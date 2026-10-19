"""KISSKI's OpenAI-compatible Chat Completions endpoint."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from typing import Any

from gta.model_definitions import (
    DEFAULT_KISSKI_BASE_URL,
    get_kisski_chat_completion_params,
)

from ..events import (
    CompletionEvent,
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolCallEvent,
    close_events,
    closing_events,
    final_response,
)
from ..models import (
    CompletionRequest,
    CompletionResponse,
    SamplingSettings,
    ToolCall,
    ToolDefinition,
    Usage,
)
from ..policy import CLIENT_TIMEOUT_CEILING_SECONDS
from ..runtime import completion_runtime_facts
from ..service import Credentials
from ._common import (
    client_timeout,
    close_provider_client,
    finished_response,
    json_arguments,
    parsed_tool_call,
    require_api,
    translate_error,
)

# Changes when this adapter's wire translation changes; capability probes are keyed on it.
ADAPTER_VERSION = "chat-completions/2"
KISSKI_BASE_URL = DEFAULT_KISSKI_BASE_URL
# Chat Completions reports a response cut off at max_tokens as "length".
LENGTH_LIMIT_REASON = "length"
# Reasoning text some OpenAI-compatible servers (vLLM) add to a streamed delta.
REASONING_DELTA_FIELDS = ("reasoning_content", "reasoning")


def _request_id(stream: Any) -> str | None:
    headers = getattr(getattr(stream, "response", None), "headers", None) or {}
    value = headers.get("x-request-id")
    return value if isinstance(value, str) else None


def chat_usage(raw_usage: Any) -> Usage:
    """Cached and reasoning counts are optional extensions; absent means unknown."""
    if raw_usage is None:
        return Usage()
    prompt_details = getattr(raw_usage, "prompt_tokens_details", None)
    completion_details = getattr(raw_usage, "completion_tokens_details", None)
    return Usage(
        input_tokens=getattr(raw_usage, "prompt_tokens", None),
        output_tokens=getattr(raw_usage, "completion_tokens", None),
        cached_input_tokens=getattr(prompt_details, "cached_tokens", None),
        reasoning_tokens=getattr(completion_details, "reasoning_tokens", None),
    )


def _default_client(**kwargs: Any) -> Any:
    from openai import AsyncOpenAI

    return AsyncOpenAI(**kwargs)


def sampling_params(request: CompletionRequest) -> dict[str, Any]:
    """The request's temperature, or GTA's KISSKI defaults for this model."""
    if request.temperature is not None:
        return {"temperature": request.temperature}
    defaults = get_kisski_chat_completion_params(request.model)
    return {
        key: defaults[key]
        for key in ("temperature", "top_p", "extra_body")
        if key in defaults
    }


def kisski_sampling(request: CompletionRequest) -> SamplingSettings:
    params = sampling_params(request)
    top_p = params.get("top_p")
    return SamplingSettings(
        temperature=float(params["temperature"]),
        top_p=float(top_p) if isinstance(top_p, (int, float)) else None,
        source="request" if request.temperature is not None else "model_default",
    )


def chat_tool(tool: ToolDefinition) -> dict[str, Any]:
    """One function tool. ``strict`` goes in the function object only when the
    caller set it; omitted, Chat Completions calls functions non-strictly."""
    function: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description,
        "parameters": json_arguments(tool.parameters),
    }
    if tool.strict is not None:
        function["strict"] = tool.strict
    return {"type": "function", "function": function}


class KISSKIAdapter:
    """One-call clients avoid cross-user credential or session sharing."""

    def __init__(
        self,
        *,
        native_tools: bool = False,
        client_factory: Callable[..., Any] = _default_client,
        client_timeout_seconds: float = CLIENT_TIMEOUT_CEILING_SECONDS,
    ) -> None:
        self.client_timeout_seconds = client_timeout(client_timeout_seconds)
        self.provider = "kisski"
        self.native_tools = native_tools
        self.client_factory = client_factory

    async def complete(
        self, request: CompletionRequest, credentials: Credentials | None
    ) -> CompletionResponse:
        return await final_response(self.stream(request, credentials))

    async def stream(
        self, request: CompletionRequest, credentials: Credentials | None
    ) -> AsyncIterator[CompletionEvent]:
        """Text and reasoning deltas; tool calls once the choice finishes; then the response."""
        key = require_api(
            request, credentials, self.provider, native_tools=self.native_tools
        )
        assert credentials is not None
        client_args: dict[str, Any] = {
            "api_key": key,
            "max_retries": 0,
            "timeout": self.client_timeout_seconds,
        }
        client_args["base_url"] = credentials.base_url or KISSKI_BASE_URL
        client = None
        try:
            client = self.client_factory(**client_args)
            messages: list[dict[str, Any]] = []
            for message in request.messages:
                item: dict[str, Any] = {"role": message.role}
                if message.role == "tool":
                    item.update(
                        content=message.content, tool_call_id=message.tool_call_id
                    )
                else:
                    item["content"] = message.content
                    if message.tool_calls:
                        item["tool_calls"] = [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": json.dumps(
                                        json_arguments(call.arguments)
                                    ),
                                },
                            }
                            for call in message.tool_calls
                        ]
                messages.append(item)
            params: dict[str, Any] = {"model": request.model, "messages": messages}
            if request.max_output_tokens is not None:
                params["max_tokens"] = request.max_output_tokens
            sampling = kisski_sampling(request)
            params.update(sampling_params(request))
            if request.tools:
                params["tools"] = [chat_tool(tool) for tool in request.tools]
            chunks = await client.chat.completions.create(
                **params, stream=True, stream_options={"include_usage": True})
            texts: list[str] = []
            pending: dict[int, dict[str, str]] = {}
            finish: str | None = None
            raw_usage: Any = None
            served_model: str | None = None
            try:
                async for chunk in chunks:
                    raw_usage = getattr(chunk, "usage", None) or raw_usage
                    served_model = getattr(chunk, "model", None) or served_model
                    for choice in getattr(chunk, "choices", None) or ():
                        delta = choice.delta
                        for field in REASONING_DELTA_FIELDS:
                            reasoning = getattr(delta, field, None)
                            if isinstance(reasoning, str) and reasoning:
                                yield ReasoningDeltaEvent(text=reasoning)
                                break
                        if delta.content:
                            texts.append(delta.content)
                            yield TextDeltaEvent(text=delta.content)
                        for fragment in getattr(delta, "tool_calls", None) or ():
                            entry = pending.setdefault(fragment.index, {"id": "", "name": "", "arguments": ""})
                            entry["id"] = fragment.id or entry["id"]
                            function = getattr(fragment, "function", None)
                            entry["name"] += getattr(function, "name", None) or ""
                            entry["arguments"] += getattr(function, "arguments", None) or ""
                        finish = choice.finish_reason or finish
                request_id = _request_id(chunks)
            finally:
                await close_events(chunks)
            length_limited = finish == LENGTH_LIMIT_REASON
            calls: list[ToolCall] = []
            for _, entry in sorted(pending.items()):
                call = parsed_tool_call(entry["id"], entry["name"], entry["arguments"] or "{}",
                                        length_limited=length_limited)
                if call is not None:
                    calls.append(call)
                    yield ToolCallEvent(call=call)
            response = finished_response(
                content="".join(texts), calls=tuple(calls), state=None,
                usage=chat_usage(raw_usage),
                length_limited=length_limited, provider_reason=finish,
                runtime_facts=completion_runtime_facts(self, sdk_name="openai"
                    if self.client_factory is _default_client else None),
                provider_model=served_model, request_id=request_id, sampling=sampling,
            )
            for closing in closing_events(response):
                yield closing
        except Exception as error:
            from ..errors import GTAProviderError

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
