"""Gemini Developer API adapter using the official asynchronous Google SDK."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import uuid4

from ..errors import GTAProviderError, InvalidRequestError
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
    tool_result_name,
    translate_error,
)


def _default_client(**kwargs: Any) -> Any:
    from google import genai

    return genai.Client(**kwargs)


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
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                id=None
                                if call.id.startswith("gemini-local-")
                                else call.id,
                                name=call.name,
                                args=json_arguments(call.arguments),
                            )
                        )
                    )
                if message.role == "tool":
                    name = tool_result_name(request, message.tool_call_id or "")
                    parts.append(
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=None
                                if (message.tool_call_id or "").startswith(
                                    "gemini-local-"
                                )
                                else message.tool_call_id,
                                name=name,
                                response={"result": message.content or ""},
                            )
                        )
                    )
                contents.append(
                    types.Content(
                        role="model" if message.role == "assistant" else "user",
                        parts=parts,
                    )
                )
            config: dict[str, Any] = {
                "automatic_function_calling": types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            }
            if system:
                config["system_instruction"] = system
            if request.max_output_tokens is not None:
                config["max_output_tokens"] = request.max_output_tokens
            if request.temperature is not None:
                config["temperature"] = request.temperature
            if request.tools:
                declarations = [
                    types.FunctionDeclaration(
                        name=tool.name,
                        description=tool.description,
                        parameters_json_schema=json_arguments(tool.parameters),
                    )
                    for tool in request.tools
                ]
                config["tools"] = [types.Tool(function_declarations=declarations)]
            raw = await client.aio.models.generate_content(
                model=request.model,
                contents=contents,
                config=types.GenerateContentConfig(**config),
            )
            candidates = getattr(raw, "candidates", None) or []
            if not candidates:
                raise InvalidRequestError("Provider returned no candidate")
            candidate = candidates[0]
            native_content = getattr(candidate, "content", None)
            if native_content is None:
                raise InvalidRequestError("Provider returned empty candidate content")
            parts = getattr(native_content, "parts", None) or []
            text = "".join(
                part.text
                for part in parts
                if getattr(part, "text", None) and not getattr(part, "thought", False)
            )
            calls = tuple(
                ToolCall(
                    id=function_call.id or f"gemini-local-{uuid4().hex}",
                    name=function_call.name,
                    arguments=tool_arguments(function_call.args or {}),
                )
                for part in parts
                if (function_call := getattr(part, "function_call", None)) is not None
            )
            usage_raw = getattr(raw, "usage_metadata", None)
            usage = Usage(
                input_tokens=getattr(usage_raw, "prompt_token_count", None),
                output_tokens=getattr(usage_raw, "candidates_token_count", None),
                cached_input_tokens=getattr(
                    usage_raw, "cached_content_token_count", None
                ),
            )
            finish = getattr(candidate, "finish_reason", None)
            return CompletionResponse(
                runtime_facts=completion_runtime_facts(self, sdk_name="google-genai"
                    if self.client_factory is _default_client else None),
                message=Message(
                    role="assistant",
                    content=text or None,
                    tool_calls=calls,
                    provider_state=SessionState(
                        version=1,
                        provider=request.provider,
                        model=request.model,
                        connection_mode=request.connection_mode,
                        data={
                            "content": native_content.model_dump(
                                mode="json", exclude_none=True
                            )
                        },
                    ),
                ),
                usage=usage,
                finish_reason=str(finish) if finish is not None else None,
                provider_model=getattr(raw, "model_version", None),
                request_id=getattr(raw, "response_id", None),
            )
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
