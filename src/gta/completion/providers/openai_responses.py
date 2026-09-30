"""OpenAI Responses API adapter with full-transcript function-call replay."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, cast

from ..errors import GTAProviderError, InvalidRequestError
from ..models import (
    CompletionRequest,
    CompletionResponse,
    Message,
    SessionState,
    ToolCall,
    Usage,
)
from ..runtime import completion_runtime_facts
from ..service import Credentials
from ._common import (
    close_provider_client,
    json_arguments,
    require_api,
    tool_arguments,
    translate_error,
)


def _default_client(**kwargs: Any) -> Any:
    from openai import AsyncOpenAI

    return AsyncOpenAI(**kwargs)


class OpenAIAdapter:
    def __init__(
        self,
        *,
        native_tools: bool = False,
        client_factory: Callable[..., Any] = _default_client,
    ) -> None:
        self.native_tools = native_tools
        self.client_factory = client_factory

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
        try:
            client = self.client_factory(api_key=key, max_retries=0, timeout=60.0)
            inputs: list[dict[str, Any]] = []
            for message in request.messages:
                if message.role == "assistant" and message.provider_state is not None:
                    native_output = message.provider_state.data.get("output")
                    if not isinstance(native_output, (list, tuple)) or not all(
                        isinstance(item, dict) for item in native_output
                    ):
                        raise InvalidRequestError("Invalid OpenAI response state")
                    inputs.extend(cast(list[dict[str, Any]], native_output))
                    continue
                if message.role == "tool":
                    inputs.append(
                        {
                            "type": "function_call_output",
                            "call_id": message.tool_call_id,
                            "output": message.content or "",
                        }
                    )
                    continue
                if message.content is not None:
                    inputs.append({"role": message.role, "content": message.content})
                for call in message.tool_calls:
                    inputs.append(
                        {
                            "type": "function_call",
                            "call_id": call.id,
                            "name": call.name,
                            "arguments": json.dumps(json_arguments(call.arguments)),
                        }
                    )
            params: dict[str, Any] = {
                "model": request.model,
                "input": inputs,
                "store": False,
                "include": ["reasoning.encrypted_content"],
            }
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
            raw = await client.responses.create(**params)
            native_output = [
                item.model_dump(mode="json", exclude_none=True) for item in raw.output
            ]
            texts: list[str] = []
            calls: list[ToolCall] = []
            for item in raw.output:
                if item.type == "function_call":
                    calls.append(
                        ToolCall(
                            id=item.call_id,
                            name=item.name,
                            arguments=tool_arguments(item.arguments),
                        )
                    )
                elif item.type == "message":
                    texts.extend(
                        part.text for part in item.content if part.type == "output_text"
                    )
            if not texts and not calls:
                raise InvalidRequestError("Provider returned no assistant content")
            raw_usage = getattr(raw, "usage", None)
            details = getattr(raw_usage, "input_tokens_details", None)
            incomplete = getattr(raw, "incomplete_details", None)
            finish = getattr(incomplete, "reason", None) or getattr(raw, "status", None)
            return CompletionResponse(
                runtime_facts=completion_runtime_facts(self, sdk_name="openai"
                    if self.client_factory is _default_client else None),
                message=Message(
                    role="assistant",
                    content="".join(texts) or None,
                    tool_calls=tuple(calls),
                    provider_state=SessionState(
                        version=1,
                        provider=request.provider,
                        model=request.model,
                        connection_mode=request.connection_mode,
                        data={"output": native_output},
                    ),
                ),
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
            if isinstance(error, GTAProviderError):
                raise
            raise translate_error(
                error,
                provider=request.provider,
                model=request.model,
                timeout_seconds=60.0,
            ) from None
        finally:
            if client is not None:
                await close_provider_client(client)

    async def close(self) -> None:
        """No retained client exists between calls."""
