"""Gemini Developer API adapter using the official asynchronous Google SDK.

Gemini 2.5 and later cache implicitly: a request whose start matches a recent one
is billed at the cached rate, so instructions and history keep a fixed order and
earlier model turns go back unchanged with their thought signatures. See
https://ai.google.dev/gemini-api/docs/caching.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from ..errors import GTAProviderError, InvalidRequestError
from ..events import (
    CompletionEvent,
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolCallEvent,
    close_events,
    closing_events,
    final_response,
)
from ..models import CompletionRequest, CompletionResponse, ToolCall, Usage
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
    tool_result_name,
    translate_error,
)

# Changes when this adapter's wire translation changes; capability probes are keyed on it.
ADAPTER_VERSION = "gemini-generate-content/2"
LENGTH_LIMIT_REASON = "MAX_TOKENS"
# Calls Gemini returned without an ID get a local one, never sent back to Gemini.
LOCAL_CALL_PREFIX = "gemini-local-"


def _default_client(**kwargs: Any) -> Any:
    from google import genai

    return genai.Client(**kwargs)


def _local_call_id() -> str:
    return f"{LOCAL_CALL_PREFIX}{uuid4().hex}"


def _provider_call_id(call_id: str | None) -> str | None:
    return None if call_id is None or call_id.startswith(LOCAL_CALL_PREFIX) else call_id


def generate_content_args(request: CompletionRequest) -> dict[str, Any]:
    """``contents`` and ``config`` for generate_content, in a fixed order."""
    from google.genai import types

    system = "\n\n".join(
        message.content or ""
        for message in request.messages
        if message.role in ("system", "developer")
    )
    contents: list[Any] = []
    for message in request.messages:
        if message.role in ("system", "developer"):
            continue
        if message.role == "assistant" and message.provider_state is not None:
            native_content = message.provider_state.data.get("content")
            if not isinstance(native_content, dict):
                raise InvalidRequestError("Invalid Gemini response state")
            contents.append(types.Content.model_validate(native_content))
            continue
        parts: list[Any] = []
        if message.content is not None:
            parts.append(types.Part.from_text(text=message.content))
        for call in message.tool_calls:
            parts.append(types.Part(function_call=types.FunctionCall(
                id=_provider_call_id(call.id), name=call.name, args=json_arguments(call.arguments),
            )))
        if message.role == "tool":
            parts.append(types.Part(function_response=types.FunctionResponse(
                id=_provider_call_id(message.tool_call_id),
                name=tool_result_name(request, message.tool_call_id or ""),
                response={"result": message.content or ""},
            )))
        contents.append(types.Content(
            role="model" if message.role == "assistant" else "user", parts=parts,
        ))
    config: dict[str, Any] = {
        "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True)
    }
    if system:
        config["system_instruction"] = system
    if request.tools:
        # `ToolDefinition.strict` is OpenAI's switch; this adapter ignores it.
        config["tools"] = [types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name=tool.name, description=tool.description,
                parameters_json_schema=json_arguments(tool.parameters),
            )
            for tool in request.tools
        ])]
    if request.max_output_tokens is not None:
        config["max_output_tokens"] = request.max_output_tokens
    if request.temperature is not None:
        config["temperature"] = request.temperature
    return {"model": request.model, "contents": contents,
            "config": types.GenerateContentConfig(**config)}


def content_usage(usage_metadata: Any) -> Usage:
    """Map ``usageMetadata``; thought tokens are billed output, as OpenAI's reasoning is.

    Gemini's JSON omits a count that is zero (proto3), so within reported metadata a
    missing cached or thought count is 0. Missing metadata leaves everything unknown.
    """
    if usage_metadata is None:
        return Usage()
    prompt = getattr(usage_metadata, "prompt_token_count", None)
    candidates = getattr(usage_metadata, "candidates_token_count", None)
    thoughts = getattr(usage_metadata, "thoughts_token_count", None) or 0
    cached = getattr(usage_metadata, "cached_content_token_count", None) or 0
    return Usage(
        input_tokens=prompt,
        output_tokens=candidates + thoughts if candidates is not None else None,
        cached_input_tokens=cached if prompt is not None else None,
        reasoning_tokens=thoughts if candidates is not None else None,
    )


def finish_reason_name(candidate: Any) -> str | None:
    finish = getattr(candidate, "finish_reason", None)
    if finish is None:
        return None
    return str(getattr(finish, "value", finish))


def completed_response(
    raw: Any, request: CompletionRequest, *, local_call_ids: Mapping[int, str] | None = None,
) -> CompletionResponse:
    """The assistant turn, or OutputLimitReachedError when it stopped at the cap.

    ``local_call_ids`` keeps the IDs already streamed for calls Gemini left unnamed,
    keyed by part index.
    """
    candidates = getattr(raw, "candidates", None) or []
    if not candidates:
        raise InvalidRequestError("Provider returned no candidate")
    candidate = candidates[0]
    native_content = getattr(candidate, "content", None)
    finish = finish_reason_name(candidate)
    length_limited = finish == LENGTH_LIMIT_REASON
    usage = content_usage(getattr(raw, "usage_metadata", None))
    if native_content is None:
        if length_limited:
            native_content_parts: list[Any] = []
        else:
            raise InvalidRequestError("Provider returned empty candidate content")
    else:
        native_content_parts = list(getattr(native_content, "parts", None) or [])
    text = "".join(
        part.text for part in native_content_parts
        if getattr(part, "text", None) and not getattr(part, "thought", False)
    )
    calls: list[ToolCall] = []
    for index, part in enumerate(native_content_parts):
        function_call = getattr(part, "function_call", None)
        if function_call is None:
            continue
        call_id = function_call.id or (local_call_ids or {}).get(index) or _local_call_id()
        call = parsed_tool_call(
            call_id, function_call.name, function_call.args or {}, length_limited=length_limited,
        )
        if call is not None:
            calls.append(call)
    return finished_response(
        content=text, calls=tuple(calls),
        state=native_state(request, {
            "content": native_content.model_dump(mode="json", exclude_none=True)
        }) if native_content is not None else None,
        usage=usage, length_limited=length_limited, provider_reason=finish,
        provider_model=getattr(raw, "model_version", None),
        request_id=getattr(raw, "response_id", None),
    )


class GeminiAdapter:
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
        """Text and thought deltas, complete function calls, then usage and the response.

        Returned parts are kept as received, signatures included, for unchanged replay.
        """
        key = require_api(
            request, credentials, "google", native_tools=self.native_tools
        )
        if credentials is not None and credentials.base_url:
            raise InvalidRequestError(
                "Gemini API connection does not accept a custom base URL"
            )
        from google.genai import types

        client = None
        try:
            client = self.client_factory(
                api_key=key,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(attempts=1), timeout=int(self.client_timeout_seconds * 1000)
                ),
            )
            chunks = await client.aio.models.generate_content_stream(**generate_content_args(request))
            parts: list[Any] = []
            local_ids: dict[int, str] = {}
            last = SimpleNamespace(finish_reason=None, usage_metadata=None,
                                   model_version=None, response_id=None)
            try:
                async for chunk in chunks:
                    candidates = getattr(chunk, "candidates", None) or []
                    candidate = candidates[0] if candidates else None
                    content = getattr(candidate, "content", None)
                    for part in getattr(content, "parts", None) or []:
                        parts.append(part)
                        text = getattr(part, "text", None)
                        if text:
                            yield (ReasoningDeltaEvent(text=text) if getattr(part, "thought", False)
                                   else TextDeltaEvent(text=text))
                        function_call = getattr(part, "function_call", None)
                        if function_call is not None:
                            call_id = function_call.id or local_ids.setdefault(len(parts) - 1, _local_call_id())
                            call = complete_tool_call(call_id, function_call.name, function_call.args or {})
                            if call is not None:
                                yield ToolCallEvent(call=call)
                    last.finish_reason = getattr(candidate, "finish_reason", None) or last.finish_reason
                    for field in ("usage_metadata", "model_version", "response_id"):
                        value = getattr(chunk, field, None)
                        if value is not None:
                            setattr(last, field, value)
            finally:
                await close_events(chunks)
            raw = SimpleNamespace(
                candidates=[SimpleNamespace(
                    content=types.Content(role="model", parts=parts) if parts else None,
                    finish_reason=last.finish_reason,
                )],
                usage_metadata=last.usage_metadata, model_version=last.model_version,
                response_id=last.response_id,
            )
            response = completed_response(raw, request, local_call_ids=local_ids).model_copy(update={
                "runtime_facts": completion_runtime_facts(
                    self, sdk_name="google-genai" if self.client_factory is _default_client else None),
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
                await close_provider_client(client, google=True)

    async def close(self) -> None:
        """No retained client exists between calls."""
