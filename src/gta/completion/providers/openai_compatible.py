"""KISSKI's OpenAI-compatible Chat Completions endpoint."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from gta.model_definitions import DEFAULT_KISSKI_BASE_URL

from ..models import CompletionRequest, CompletionResponse, Message, ToolCall, Usage
from ..runtime import completion_runtime_facts
from ..service import Credentials
from ._common import (
    close_provider_client,
    json_arguments,
    require_api,
    tool_arguments,
    translate_error,
)

KISSKI_BASE_URL = DEFAULT_KISSKI_BASE_URL


def _default_client(**kwargs: Any) -> Any:
    from openai import AsyncOpenAI

    return AsyncOpenAI(**kwargs)


class KISSKIAdapter:
    """One-call clients avoid cross-user credential or session sharing."""

    def __init__(
        self,
        *,
        native_tools: bool = False,
        client_factory: Callable[..., Any] = _default_client,
    ) -> None:
        self.provider = "kisski"
        self.native_tools = native_tools
        self.client_factory = client_factory

    async def complete(
        self, request: CompletionRequest, credentials: Credentials | None
    ) -> CompletionResponse:
        key = require_api(
            request, credentials, self.provider, native_tools=self.native_tools
        )
        assert credentials is not None
        client_args: dict[str, Any] = {
            "api_key": key,
            "max_retries": 0,
            "timeout": 60.0,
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
            if request.temperature is not None:
                params["temperature"] = request.temperature
            if request.tools:
                params["tools"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": json_arguments(tool.parameters),
                        },
                    }
                    for tool in request.tools
                ]
            raw = await client.chat.completions.create(**params)
            choice = raw.choices[0]
            returned = choice.message
            calls = tuple(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=tool_arguments(call.function.arguments),
                )
                for call in (getattr(returned, "tool_calls", None) or ())
            )
            raw_usage = getattr(raw, "usage", None)
            details = getattr(raw_usage, "prompt_tokens_details", None)
            usage = Usage(
                input_tokens=getattr(raw_usage, "prompt_tokens", None),
                output_tokens=getattr(raw_usage, "completion_tokens", None),
                cached_input_tokens=getattr(details, "cached_tokens", None),
            )
            return CompletionResponse(
                runtime_facts=completion_runtime_facts(self, sdk_name="openai"
                    if self.client_factory is _default_client else None),
                message=Message(
                    role="assistant", content=returned.content, tool_calls=calls
                ),
                usage=usage,
                finish_reason=choice.finish_reason,
                provider_model=getattr(raw, "model", None),
                request_id=getattr(raw, "_request_id", None),
            )
        except Exception as error:
            from ..errors import GTAProviderError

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
