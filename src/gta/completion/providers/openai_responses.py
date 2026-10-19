"""OpenAI Responses API adapter with full-transcript function-call replay.

Calls are stateless by default (``store=False``): encrypted reasoning items come
back as opaque provider state and go out again unchanged, so reasoning models keep
their context and their prompt-cache prefix. Instructions travel as developer input
messages ahead of the history, never as top-level ``instructions``; see
https://developers.openai.com/api/docs/guides/prompt-caching.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from typing import Any, cast

from ..errors import (
    GTAProviderError,
    InvalidRequestError,
    ProviderCleanupError,
    ProviderRequestTimeoutError,
    RateLimitedError,
    UnavailableError,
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
from .openai_sessions import OpenAISessions, ResponseCursor

# Changes when this adapter's wire translation changes; capability probes are keyed on it.
ADAPTER_VERSION = "openai-responses/3"
ENCRYPTED_REASONING = "reasoning.encrypted_content"
REASONING_DELTAS = frozenset({
    "response.reasoning_summary_text.delta", "response.reasoning_text.delta",
})
# Responses stops early with this incomplete reason when it reaches max_output_tokens.
LENGTH_LIMIT_REASON = "max_output_tokens"


def _default_client(**kwargs: Any) -> Any:
    from openai import AsyncOpenAI

    return AsyncOpenAI(**kwargs)


def response_inputs(messages: tuple[Message, ...]) -> list[dict[str, Any]]:
    """The ordered input items; earlier items never change as the history grows."""
    inputs: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "assistant" and message.provider_state is not None:
            native_output = message.provider_state.data.get("output")
            if not isinstance(native_output, (list, tuple)) or not all(isinstance(item, dict) for item in native_output):
                raise InvalidRequestError("Invalid OpenAI response state")
            inputs.extend(cast(list[dict[str, Any]], native_output))
        elif message.role == "tool":
            inputs.append({"type": "function_call_output", "call_id": message.tool_call_id,
                           "output": message.content or ""})
        else:
            if message.content is not None:
                # Developer messages carry GTA's system and developer instructions.
                role = "developer" if message.role in ("system", "developer") else message.role
                inputs.append({"role": role, "content": message.content})
            inputs.extend({"type": "function_call", "call_id": call.id, "name": call.name,
                           "arguments": json.dumps(json_arguments(call.arguments))} for call in message.tool_calls)
    return inputs


def response_params(
    request: CompletionRequest, *, offset: int = 0, previous_response_id: str | None = None,
    encrypted_reasoning: bool = True,
) -> dict[str, Any]:
    """Request parameters in a fixed order, with nothing that varies per call."""
    params: dict[str, Any] = {
        "model": request.model,
        "input": response_inputs(request.messages[offset:]),
    }
    if request.tools:
        # Without `strict`, Responses makes a schema strict where it can, which
        # forces the model to fill every optional argument. Strict needs every
        # property required and `additionalProperties: false`, which arbitrary
        # caller schemas rarely meet, so strict is opt-in here.
        params["tools"] = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": json_arguments(tool.parameters),
                "strict": tool.strict is True,
            }
            for tool in request.tools
        ]
    params["store"] = request.session_context is not None
    if encrypted_reasoning:
        params["include"] = [ENCRYPTED_REASONING]
    if previous_response_id is not None:
        params["previous_response_id"] = previous_response_id
    if request.prompt_cache_key is not None:
        params["prompt_cache_key"] = request.prompt_cache_key
    if request.max_output_tokens is not None:
        params["max_output_tokens"] = request.max_output_tokens
    if request.temperature is not None:
        params["temperature"] = request.temperature
    return params


def response_usage(raw_usage: Any) -> Usage:
    if raw_usage is None:
        return Usage()
    input_details = getattr(raw_usage, "input_tokens_details", None)
    output_details = getattr(raw_usage, "output_tokens_details", None)
    return Usage(
        input_tokens=getattr(raw_usage, "input_tokens", None),
        output_tokens=getattr(raw_usage, "output_tokens", None),
        cached_input_tokens=getattr(input_details, "cached_tokens", None),
        cache_write_input_tokens=getattr(input_details, "cache_write_tokens", None),
        reasoning_tokens=getattr(output_details, "reasoning_tokens", None),
    )


def completed_response(raw: Any, request: CompletionRequest) -> CompletionResponse:
    """The assistant turn, or OutputLimitReachedError when it stopped at the cap."""
    incomplete = getattr(raw, "incomplete_details", None)
    reason = getattr(incomplete, "reason", None)
    length_limited = reason == LENGTH_LIMIT_REASON
    texts: list[str] = []
    calls: list[ToolCall] = []
    for item in raw.output:
        if item.type == "function_call":
            call = parsed_tool_call(item.call_id, item.name, item.arguments, length_limited=length_limited)
            if call is not None:
                calls.append(call)
        elif item.type == "message":
            texts.extend(part.text for part in item.content if part.type == "output_text")
    return finished_response(
        content="".join(texts), calls=tuple(calls),
        state=native_state(request, {"output": [
            item.model_dump(mode="json", exclude_none=True) for item in raw.output
        ]}),
        usage=response_usage(getattr(raw, "usage", None)),
        length_limited=length_limited,
        provider_reason=reason or getattr(raw, "status", None),
        provider_model=getattr(raw, "model", None),
        request_id=getattr(raw, "_request_id", None) or getattr(raw, "id", None),
    )


def failed_stream_error(code: object) -> GTAProviderError:
    """A failure the provider reported inside an accepted stream; its code only."""
    if code == "rate_limit_exceeded":
        return RateLimitedError("Provider rate limit reached")
    if code in ("server_error", "internal_error", None):
        return UnavailableError("Provider stream failed")
    return InvalidRequestError("Provider response failed")


def refuses_encrypted_reasoning(error: Exception) -> bool:
    """A model without reasoning rejects ``include`` with a 400 naming that parameter."""
    return getattr(error, "status_code", None) == 400 and getattr(error, "param", None) == "include"


async def _retained_prefix(client: Any, cursor: ResponseCursor | None) -> tuple[str | None, int]:
    if cursor is None:
        return None, 0
    try:
        prior = await client.responses.retrieve(cursor.response_id)
    except Exception as error:
        if getattr(error, "status_code", None) == 404:
            return None, 0
        raise
    if getattr(prior, "id", None) == cursor.response_id and getattr(prior, "store", None) is True and (
        getattr(prior, "status", None) == "completed"
    ):
        return cursor.response_id, cursor.prefix_length
    return None, 0


class OpenAIAdapter:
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
        self._sessions = OpenAISessions()
        # Models that refused encrypted reasoning once; they are not asked again.
        self._without_encrypted_reasoning: set[str] = set()

    async def _open_stream(self, client: Any, request: CompletionRequest, **context: Any) -> Any:
        encrypted = request.model not in self._without_encrypted_reasoning
        try:
            return await client.responses.create(
                **response_params(request, encrypted_reasoning=encrypted, **context), stream=True)
        except Exception as error:
            if not encrypted or not refuses_encrypted_reasoning(error):
                raise
        # The refusal came before any generation, so asking again cannot bill twice.
        self._without_encrypted_reasoning.add(request.model)
        return await client.responses.create(
            **response_params(request, encrypted_reasoning=False, **context), stream=True)

    async def complete(
        self, request: CompletionRequest, credentials: Credentials | None
    ) -> CompletionResponse:
        return await final_response(self.stream(request, credentials))

    async def stream(
        self, request: CompletionRequest, credentials: Credentials | None
    ) -> AsyncIterator[CompletionEvent]:
        """Text and reasoning deltas, complete tool calls, then usage and the response."""
        key = require_api(
            request, credentials, "openai", native_tools=self.native_tools
        )
        if credentials is not None and credentials.base_url:
            raise InvalidRequestError(
                "OpenAI connection does not accept a custom base URL"
            )
        client = None
        submitted = False
        try:
            client = self.client_factory(
                api_key=key, max_retries=0, timeout=self.client_timeout_seconds
            )
            cursor = self._sessions.continuation(request, credentials)
            previous_id, offset = await _retained_prefix(client, cursor)
            submitted = True
            events = await self._open_stream(
                client, request, offset=offset, previous_response_id=previous_id)
            raw = None
            try:
                async for event in events:
                    kind = getattr(event, "type", None)
                    if kind == "response.output_text.delta" and event.delta:
                        yield TextDeltaEvent(text=event.delta)
                    elif kind in REASONING_DELTAS and event.delta:
                        yield ReasoningDeltaEvent(text=event.delta)
                    elif kind == "response.output_item.done" and event.item.type == "function_call":
                        call = complete_tool_call(event.item.call_id, event.item.name, event.item.arguments)
                        if call is not None:
                            yield ToolCallEvent(call=call)
                    elif kind in ("response.completed", "response.incomplete"):
                        raw = event.response
                    elif kind == "response.failed":
                        raise failed_stream_error(getattr(getattr(event.response, "error", None), "code", None))
                    elif kind == "error":
                        raise failed_stream_error(getattr(event, "code", None))
            finally:
                await close_events(events)
            if raw is None:
                raise UnavailableError("Provider stream ended without a response")
            response = completed_response(raw, request)
            response_id = getattr(raw, "id", None)
            session = (self._sessions.issue(request, response.message, response_id, credentials)
                       if request.session_context is not None and getattr(raw, "store", None) is True
                       and getattr(raw, "status", None) == "completed"
                       and isinstance(response_id, str) and response_id else None)
            for closing in closing_events(response.model_copy(update={
                "session": session,
                "runtime_facts": completion_runtime_facts(
                    self, sdk_name="openai" if self.client_factory is _default_client else None),
            })):
                yield closing
        except Exception as error:
            translated = error if isinstance(error, GTAProviderError) else translate_error(
                error,
                provider=request.provider,
                model=request.model,
                timeout_seconds=self.client_timeout_seconds,
            )
            if submitted and request.session_context is not None and isinstance(
                translated, (UnavailableError, ProviderRequestTimeoutError),
            ):
                raise ProviderCleanupError("Retained response outcome is unconfirmed") from None
            raise translated from None
        finally:
            if client is not None:
                await close_provider_client(client)

    async def close(self) -> None:
        """No retained client exists between calls."""
        self._sessions.clear()
