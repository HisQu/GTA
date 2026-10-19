"""A response that stopped at the output limit is a typed outcome, never retried.

The provider billed it; retrying would pay twice for the same truncated work.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

from anthropic.types import TextBlock
from google.genai import types as google_types
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from gta.completion import (
    CompletionRequest,
    CompletionResponse,
    CompletionService,
    Credentials,
    Message,
    MockAdapter,
    OutputBudgetPolicy,
    OutputLimitReachedError,
    RetryPolicy,
    ToolDefinition,
    Usage,
)
from gta.completion.providers import (
    AnthropicAdapter,
    GeminiAdapter,
    KISSKIAdapter,
    OpenAIAdapter,
)
from tests.support.provider_streams import (
    anthropic_stream,
    chat_create,
    gemini_stream,
    openai_create,
)

KEY = Credentials(api_key="fixture-key")
TOOL = ToolDefinition(name="lookup", description="Lookup", parameters={"type": "object"})


def request(provider: str, connection_mode: str = "api") -> CompletionRequest:
    return CompletionRequest(provider=provider, model="m", connection_mode=connection_mode,
                             max_output_tokens=64, tools=(TOOL,),
                             messages=(Message(role="user", content="Summarise"),))


class ProviderLengthStopTests(unittest.IsolatedAsyncioTestCase):
    async def assert_limited(self, adapter: object, provider: str, reason: str, text: str) -> None:
        with self.assertRaises(OutputLimitReachedError) as raised:
            await adapter.complete(request(provider), KEY)  # type: ignore[attr-defined]
        error = raised.exception
        self.assertEqual(error.provider_reason, reason)
        self.assertEqual(error.partial.message.content, text)
        self.assertEqual(error.partial.message.tool_calls, ())  # the cut-off call is dropped
        self.assertEqual(error.usage.output_tokens, 64)

    async def test_openai_max_output_tokens(self) -> None:
        raw = NS(output=[
            ResponseOutputMessage(id="m", type="message", role="assistant", status="incomplete",
                                  content=[ResponseOutputText(type="output_text", text="Part", annotations=[])]),
            ResponseFunctionToolCall(type="function_call", call_id="c", name="lookup", arguments='{"q": "un'),
        ], usage=NS(input_tokens=9, output_tokens=64), model="m", _request_id=None, id="r",
            status="incomplete", incomplete_details=NS(reason="max_output_tokens"))
        adapter = OpenAIAdapter(native_tools=True, client_factory=lambda **_: NS(
            responses=NS(create=openai_create(raw)), close=AsyncMock()))
        await self.assert_limited(adapter, "openai", "max_output_tokens", "Part")

    async def test_anthropic_max_tokens(self) -> None:
        # Outside streaming the SDK parses tool input, so the cut-off part is text here.
        raw = NS(content=[TextBlock(type="text", text="Part")],
                 usage=NS(input_tokens=9, output_tokens=64, cache_read_input_tokens=0,
                          cache_creation_input_tokens=0),
                 stop_reason="max_tokens", model="m", id="r")
        adapter = AnthropicAdapter(native_tools=True, client_factory=lambda **_: NS(
            messages=NS(stream=anthropic_stream(raw)), close=AsyncMock()))
        await self.assert_limited(adapter, "anthropic", "max_tokens", "Part")

    async def test_gemini_max_tokens(self) -> None:
        raw = NS(candidates=[NS(content=google_types.Content(role="model", parts=[google_types.Part(text="Part")]),
                                finish_reason=google_types.FinishReason.MAX_TOKENS)],
                 usage_metadata=NS(prompt_token_count=9, candidates_token_count=64),
                 model_version="m", response_id="r")
        client = NS(aio=NS(models=NS(generate_content_stream=gemini_stream(raw)), aclose=AsyncMock()),
                    close=lambda: None)
        await self.assert_limited(GeminiAdapter(native_tools=True, client_factory=lambda **_: client),
                                  "google", "MAX_TOKENS", "Part")

    async def test_chat_completions_length(self) -> None:
        cut = NS(id="c", function=NS(name="lookup", arguments='{"q": "un'))
        raw = NS(choices=[NS(message=NS(content="Part", tool_calls=[cut]), finish_reason="length")],
                 usage=NS(prompt_tokens=9, completion_tokens=64), model="m", _request_id=None)
        adapter = KISSKIAdapter(native_tools=True, client_factory=lambda **_: NS(
            chat=NS(completions=NS(create=chat_create(raw))), close=AsyncMock()))
        await self.assert_limited(adapter, "kisski", "length", "Part")

    async def test_nothing_usable_still_reports_usage(self) -> None:
        raw = NS(choices=[NS(message=NS(content=None, tool_calls=None), finish_reason="length")],
                 usage=NS(prompt_tokens=9, completion_tokens=64), model="m", _request_id=None)
        adapter = KISSKIAdapter(client_factory=lambda **_: NS(
            chat=NS(completions=NS(create=chat_create(raw))), close=AsyncMock()))
        with self.assertRaises(OutputLimitReachedError) as raised:
            await adapter.complete(request("kisski").model_copy(update={"tools": ()}), KEY)
        self.assertIsNone(raised.exception.partial)
        self.assertEqual(raised.exception.usage.input_tokens, 9)


class ServiceLengthStopTests(unittest.IsolatedAsyncioTestCase):
    def limited(self) -> OutputLimitReachedError:
        partial = CompletionResponse(message=Message(role="assistant", content="Part"))
        return OutputLimitReachedError(partial=partial, usage=Usage(output_tokens=64),
                                       provider_reason="length")

    async def test_service_never_retries_and_records_the_budget(self) -> None:
        answer = CompletionResponse(message=Message(role="assistant", content="ok"))
        adapter = MockAdapter([self.limited(), answer])
        service = CompletionService(adapter, policy=RetryPolicy(3, 5, 0, 0))
        budgeted = request("fixture", "mock").model_copy(update={
            "tools": (), "output_budget": OutputBudgetPolicy(context_window_tokens=10_000, prompt_tokens=100),
        })
        with self.assertRaises(OutputLimitReachedError) as raised:
            await service.complete(budgeted)
        self.assertEqual(len(adapter.requests), 1)
        self.assertEqual(raised.exception.output_budget.effective_cap, 64)

    async def test_emulated_tools_send_no_correction_after_a_length_stop(self) -> None:
        answer = CompletionResponse(message=Message(role="assistant", content="ok"))
        adapter = MockAdapter([self.limited(), answer])
        emulated = request("fixture", "mock").model_copy(update={"tool_mode": "emulated"})
        with self.assertRaises(OutputLimitReachedError):
            await CompletionService(adapter, policy=RetryPolicy(3, 5, 0, 0)).complete(emulated)
        self.assertEqual(len(adapter.requests), 1)


if __name__ == "__main__":
    unittest.main()
