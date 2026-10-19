"""One minimal request that shows whether a model calls a tool natively.

The probe offers a single dummy tool and asks the model to call it, with a small
output cap and a time limit. A call to the tool means yes. A plain text answer,
or a provider that rejects the tool parameter (400), means no. Anything else (a
key, credit, rate or availability problem, a timeout, or output cut off before a
call) is inconclusive: it is raised or returned as None and never cached.
"""

from __future__ import annotations

from ..errors import InvalidRequestError, OutputLimitReachedError
from ..models import CompletionRequest, CompletionResponse, Message, ToolDefinition
from ..policy import RetryPolicy
from ..service import CompletionAdapter, CompletionService, Credentials

PROBE_TOOL = ToolDefinition(
    name="gta_probe_echo",
    description="Echo a short value back to the caller.",
    parameters={"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]},
)
PROBE_PROMPT = 'Call the gta_probe_echo tool with value "ok". Do not answer in text.'
# Room for a reasoning model to think briefly before it calls the tool.
PROBE_MAX_OUTPUT_TOKENS = 512
PROBE_TIMEOUT_SECONDS = 30.0


def probe_request(provider: str, model: str) -> CompletionRequest:
    return CompletionRequest(
        provider=provider, model=model, tools=(PROBE_TOOL,),
        max_output_tokens=PROBE_MAX_OUTPUT_TOKENS,
        messages=(Message(role="user", content=PROBE_PROMPT),),
    )


def _called(response: CompletionResponse | None) -> bool:
    return response is not None and any(
        call.name == PROBE_TOOL.name for call in response.message.tool_calls)


async def probe_native_tool_calls(
    adapter: CompletionAdapter, provider: str, model: str, credentials: Credentials,
    *, timeout_seconds: float = PROBE_TIMEOUT_SECONDS,
) -> bool | None:
    """True or False when conclusive; None when the output ran out first.

    ``adapter`` must have native tools enabled. One attempt, no retries.
    """
    service = CompletionService(
        adapter, policy=RetryPolicy(max_attempts=1, timeout_seconds=timeout_seconds))
    try:
        response = await service.complete(probe_request(provider, model), credentials)
    except OutputLimitReachedError as error:
        return True if _called(error.partial) else None
    except InvalidRequestError as error:
        from ..errors import ContextTooLongError

        if isinstance(error, ContextTooLongError):
            return None
        return False
    return _called(response)


__all__ = [
    "PROBE_MAX_OUTPUT_TOKENS",
    "PROBE_TIMEOUT_SECONDS",
    "PROBE_TOOL",
    "probe_native_tool_calls",
    "probe_request",
]
