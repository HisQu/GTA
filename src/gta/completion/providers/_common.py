"""Small shared validation and error translation for API adapters."""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, cast

from pydantic import JsonValue

from ..errors import (
    AuthenticationError,
    ContextTooLongError,
    GTAProviderError,
    InvalidRequestError,
    OutputLimitReachedError,
    ProviderCleanupError,
    ProviderRequestTimeoutError,
    RateLimitedError,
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
from ..service import Credentials
from ._quota import credit_exhaustion, provider_retry_after


async def close_provider_client(client: Any, *, google: bool = False) -> None:
    """Close one scoped SDK client without changing the call's primary outcome."""
    primary_error = sys.exc_info()[0] is not None
    cleanup_error: Exception | None = None
    if google:
        try:
            await client.aio.aclose()
        except Exception as error:
            cleanup_error = error
        finally:
            try:
                client.close()
            except Exception as error:
                cleanup_error = error
    else:
        try:
            await client.close()
        except Exception as error:
            cleanup_error = error
    if cleanup_error is not None and not primary_error:
        raise ProviderCleanupError("Provider client cleanup failed") from None


def require_api(
    request: CompletionRequest,
    credentials: Credentials | None,
    provider: str,
    *,
    native_tools: bool,
) -> str:
    if request.provider != provider or request.connection_mode != "api":
        raise InvalidRequestError(
            "Adapter requires its explicit provider and API connection mode"
        )
    if (
        credentials is None
        or not credentials.api_key
        or not credentials.api_key.strip()
    ):
        raise AuthenticationError("API credential required")
    if request.tools and not native_tools:
        raise InvalidRequestError("Native tools are not verified for this model")
    return credentials.api_key


def tool_arguments(value: Any) -> dict[str, JsonValue]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            raise InvalidRequestError(
                "Provider returned malformed tool arguments"
            ) from None
    if not isinstance(value, Mapping):
        raise InvalidRequestError("Provider returned non-object tool arguments")
    # ToolCall validates JSON safety, including nested values, at construction.
    return cast(dict[str, JsonValue], dict(value))


def parsed_tool_call(
    call_id: str, name: str, raw_arguments: Any, *, length_limited: bool,
) -> ToolCall | None:
    """A complete tool call; a call cut off by the output limit is dropped."""
    try:
        return ToolCall(id=call_id, name=name, arguments=tool_arguments(raw_arguments))
    except InvalidRequestError:
        if length_limited:
            return None
        raise


def complete_tool_call(call_id: str, name: str, raw_arguments: Any) -> ToolCall | None:
    """A streamed tool call whose arguments parse; otherwise the final response decides."""
    return parsed_tool_call(call_id, name, raw_arguments, length_limited=True)


def native_state(request: CompletionRequest, data: dict[str, Any]) -> SessionState:
    """Provider output to replay unchanged, bound to this request's identity."""
    return SessionState(
        version=1, provider=request.provider, model=request.model,
        connection_mode=request.connection_mode, data=data,
    )


def finished_response(
    *, content: str | None, calls: tuple[ToolCall, ...], state: SessionState | None,
    usage: Usage, length_limited: bool, provider_reason: str | None, **fields: Any,
) -> CompletionResponse:
    """The completed response, or OutputLimitReachedError carrying the partial one.

    A response that stopped at the output limit was billed; it is never retried.
    """
    response = None
    if content or calls:
        message = Message(role="assistant", content=content or None, tool_calls=calls,
                          provider_state=state)
        response = CompletionResponse(message=message, usage=usage,
                                      finish_reason=provider_reason, **fields)
    if length_limited:
        raise OutputLimitReachedError(partial=response, usage=usage,
                                      provider_reason=provider_reason or "length")
    if response is None:
        raise InvalidRequestError("Provider returned no assistant content")
    return response


def tool_result_name(request: CompletionRequest, call_id: str) -> str:
    for message in reversed(request.messages):
        for call in message.tool_calls:
            if call.id == call_id:
                return call.name
    raise InvalidRequestError("Tool response has no matching prior call")


def json_arguments(value: Mapping[str, Any]) -> dict[str, Any]:
    # Contract models have already validated JSON safety.
    return cast(dict[str, Any], json.loads(json.dumps(dict(value))))


def retry_after(error: Exception) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}
    raw: object = headers.get("retry-after") or headers.get("Retry-After")
    try:
        seconds = float(raw) if isinstance(raw, (str, int, float)) else None
        if seconds is None:
            return None
        return max(0.0, seconds) if math.isfinite(seconds) else None
    except (ValueError, TypeError):
        if not isinstance(raw, str):
            return None
        try:
            deadline = parsedate_to_datetime(raw)
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            return max(0.0, (deadline - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, IndexError, OverflowError):
            return None


def client_timeout(value: float) -> float:
    """The SDK-level ceiling; CompletionService enforces the effective limit."""
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("client_timeout_seconds must be positive and finite")
    return float(value)


# vLLM-based OpenAI-compatible servers (KISSKI, LM Studio) report their own token
# count of a rejected prompt. Only these numbers are read, never the message text.
_MEASURED_OVERFLOW = re.compile(
    r"maximum context length is (?P<context>[\d,]+) tokens.*?"
    r"prompt contains at least (?P<prompt>[\d,]+) input tokens",
    flags=re.IGNORECASE | re.DOTALL,
)


def _measured_overflow(error: Exception, body: object) -> tuple[int, int] | None:
    message = body.get("message") if isinstance(body, Mapping) else None
    if not isinstance(message, str):
        message = getattr(error, "message", None)
    match = _MEASURED_OVERFLOW.search(message) if isinstance(message, str) else None
    if match is None:
        return None
    return int(match["context"].replace(",", "")), int(match["prompt"].replace(",", ""))


def translate_error(
    error: Exception, *, provider: str, model: str, timeout_seconds: float
) -> GTAProviderError:
    """Do not include SDK messages: they may echo request or credential data."""
    raw_status: object = getattr(error, "status_code", None) or getattr(
        error, "code", None
    )
    try:
        status = int(raw_status) if isinstance(raw_status, (str, int)) else None
    except (ValueError, TypeError):
        status = None
    name = type(error).__name__.lower()
    exhausted = credit_exhaustion(provider, error, status)
    if exhausted is not None:
        return exhausted
    if status in (401, 403) or "authentication" in name or "permission" in name:
        return AuthenticationError("Provider authentication failed")
    if status == 429 or "ratelimit" in name or "resourceexhausted" in name:
        wait = retry_after(error)
        return RateLimitedError(
            "Provider rate limit reached",
            retry_after=wait if wait is not None else provider_retry_after(provider, error),
        )
    if status == 408 or "timeout" in name:
        return ProviderRequestTimeoutError(
            provider=provider, model=model, timeout_seconds=timeout_seconds
        )
    if status in (409, 500, 502, 503, 504) or "connection" in name:
        return UnavailableError("Provider temporarily unavailable")
    if status in (400, 404, 413, 422) or "badrequest" in name or "notfound" in name:
        body = getattr(error, "body", None)
        code = body.get("code") if isinstance(body, Mapping) else None
        measured = _measured_overflow(error, body)
        if measured is not None:
            return ContextTooLongError(
                context_window_tokens=measured[0], prompt_tokens=measured[1],
            )
        if status == 413 or code in (
            "context_length_exceeded",
            "context_window_exceeded",
        ):
            return ContextTooLongError("Provider context limit exceeded")
        return InvalidRequestError("Provider rejected request")
    return InvalidRequestError("Provider response could not be processed")
