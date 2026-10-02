"""OpenAI Responses API adapter with full-transcript function-call replay."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, cast

from ..errors import (
    GTAProviderError,
    InvalidRequestError,
    ProviderCleanupError,
    ProviderRequestTimeoutError,
    UnavailableError,
)
from ..models import (
    CompletionRequest,
    CompletionResponse,
    Message,
    SessionState,
    ToolCall,
    Usage,
)
from ..policy import CLIENT_TIMEOUT_CEILING_SECONDS
from ..runtime import completion_runtime_facts
from ..service import Credentials
from ._common import (
    client_timeout,
    close_provider_client,
    json_arguments,
    require_api,
    tool_arguments,
    translate_error,
)
from .openai_sessions import OpenAISessions, ResponseCursor


def _default_client(**kwargs: Any) -> Any:
    from openai import AsyncOpenAI

    return AsyncOpenAI(**kwargs)


def _inputs(messages: tuple[Message, ...]) -> list[dict[str, Any]]:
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
                inputs.append({"role": message.role, "content": message.content})
            inputs.extend({"type": "function_call", "call_id": call.id, "name": call.name,
                           "arguments": json.dumps(json_arguments(call.arguments))} for call in message.tool_calls)
    return inputs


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


def _assistant_message(raw: Any, request: CompletionRequest) -> Message:
    texts: list[str] = []
    calls: list[ToolCall] = []
    for item in raw.output:
        if item.type == "function_call":
            calls.append(ToolCall(id=item.call_id, name=item.name, arguments=tool_arguments(item.arguments)))
        elif item.type == "message":
            texts.extend(part.text for part in item.content if part.type == "output_text")
    if not texts and not calls:
        raise InvalidRequestError("Provider returned no assistant content")
    return Message(role="assistant", content="".join(texts) or None, tool_calls=tuple(calls),
        provider_state=SessionState(version=1, provider=request.provider, model=request.model,
            connection_mode=request.connection_mode,
            data={"output": [item.model_dump(mode="json", exclude_none=True) for item in raw.output]}))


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

    async def complete(
        self, request: CompletionRequest, credentials: Credentials | None
    ) -> CompletionResponse:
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
            params: dict[str, Any] = {
                "model": request.model,
                "input": _inputs(request.messages[offset:]),
                "store": request.session_context is not None,
                "include": ["reasoning.encrypted_content"],
            }
            if previous_id is not None:
                params["previous_response_id"] = previous_id
            if request.max_output_tokens is not None:
                params["max_output_tokens"] = request.max_output_tokens
            if request.temperature is not None:
                params["temperature"] = request.temperature
            if request.tools:
                params["tools"] = [
                    {
                        "type": "function",
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": json_arguments(tool.parameters),
                    }
                    for tool in request.tools
                ]
            submitted = True
            raw = await client.responses.create(**params)
            message = _assistant_message(raw, request)
            raw_usage = getattr(raw, "usage", None)
            details = getattr(raw_usage, "input_tokens_details", None)
            incomplete = getattr(raw, "incomplete_details", None)
            finish = getattr(incomplete, "reason", None) or getattr(raw, "status", None)
            response_id = getattr(raw, "id", None)
            session = (self._sessions.issue(request, message, response_id, credentials)
                       if request.session_context is not None and getattr(raw, "store", None) is True
                       and getattr(raw, "status", None) == "completed"
                       and isinstance(response_id, str) and response_id else None)
            return CompletionResponse(
                runtime_facts=completion_runtime_facts(self, sdk_name="openai"
                    if self.client_factory is _default_client else None),
                message=message, session=session,
                usage=Usage(
                    input_tokens=getattr(raw_usage, "input_tokens", None),
                    output_tokens=getattr(raw_usage, "output_tokens", None),
                    cached_input_tokens=getattr(details, "cached_tokens", None),
                ),
                finish_reason=finish,
                provider_model=getattr(raw, "model", None),
                request_id=getattr(raw, "_request_id", None)
                or getattr(raw, "id", None),
            )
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
