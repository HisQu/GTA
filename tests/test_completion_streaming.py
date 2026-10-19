"""Streaming events for the four API providers, cancellation and retry boundaries."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import AsyncMock

from anthropic.types import TextBlock, ThinkingBlock, ToolUseBlock
from google.genai import types as google_types
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from gta.completion import (
    COMPLETION_EVENT,
    CompletionRequest,
    CompletionService,
    Credentials,
    DeadlineExceededError,
    Message,
    MockAdapter,
    ReasoningDeltaEvent,
    ResponseEvent,
    RetryPolicy,
    TextDeltaEvent,
    ToolCallEvent,
    ToolDefinition,
    UnavailableError,
    UsageEvent,
)
from gta.completion.providers import (
    AnthropicAdapter,
    GeminiAdapter,
    KISSKIAdapter,
    OpenAIAdapter,
)
from tests.support.provider_streams import (
    FakeStream,
    anthropic_stream,
    openai_events,
)

KEY = Credentials(api_key="fixture-key")
TOOL = ToolDefinition(name="lookup", description="Lookup", parameters={"type": "object"})


def request(provider: str) -> CompletionRequest:
    return CompletionRequest(provider=provider, model="m", tools=(TOOL,),
                             messages=(Message(role="user", content="Find the charter"),))


async def collect(stream: Any) -> list[Any]:
    return [event async for event in stream]


def openai_raw() -> NS:
    return NS(output=[
        ResponseOutputMessage(id="msg", type="message", role="assistant", status="completed",
                              content=[ResponseOutputText(type="output_text", text="Looking", annotations=[])]),
        ResponseFunctionToolCall(type="function_call", call_id="call-1", name="lookup", arguments='{"q": "c"}'),
    ], usage=NS(input_tokens=5, output_tokens=7), model="m", _request_id=None, id="resp",
        status="completed", incomplete_details=None)


class ProviderStreamTests(unittest.IsolatedAsyncioTestCase):
    def assert_shape(self, events: list[Any], text: str, call_ids: list[str]) -> None:
        kinds = [event.type for event in events]
        self.assertEqual(kinds[-2:], ["usage", "response"])
        self.assertNotIn("usage", kinds[:-2])
        final = events[-1].response
        deltas = "".join(event.text for event in events if isinstance(event, TextDeltaEvent))
        self.assertEqual(deltas, text)
        self.assertEqual(final.message.content, text)
        streamed = [event.call.id for event in events if isinstance(event, ToolCallEvent)]
        self.assertEqual(streamed, call_ids)
        self.assertEqual([call.id for call in final.message.tool_calls], call_ids)

    async def test_openai_deltas_reasoning_tool_call_then_response(self) -> None:
        raw = openai_raw()
        events_in = openai_events(raw)
        events_in.insert(0, NS(type="response.reasoning_summary_text.delta", delta="Thinking"))
        stream = FakeStream(events_in)
        client = NS(responses=NS(create=AsyncMock(return_value=stream)), close=AsyncMock())
        adapter = OpenAIAdapter(native_tools=True, client_factory=lambda **_: client)
        events = await collect(adapter.stream(request("openai"), KEY))
        self.assertEqual(events[0], ReasoningDeltaEvent(text="Thinking"))
        self.assert_shape(events, "Looking", ["call-1"])
        self.assertTrue(stream.closed)
        client.close.assert_awaited_once()

    async def test_anthropic_text_thinking_and_tool_use(self) -> None:
        raw = NS(content=[ThinkingBlock(type="thinking", thinking="Plan", signature="s"),
                          TextBlock(type="text", text="Looking"),
                          ToolUseBlock(type="tool_use", id="tu-1", name="lookup", input={"q": "c"})],
                 usage=NS(input_tokens=1, output_tokens=2, cache_read_input_tokens=0,
                          cache_creation_input_tokens=0),
                 stop_reason="tool_use", model="m", id="msg")
        streamer = anthropic_stream(raw)
        adapter = AnthropicAdapter(native_tools=True, client_factory=lambda **_: NS(
            messages=NS(stream=streamer), close=AsyncMock()))
        events = await collect(adapter.stream(request("anthropic"), KEY))
        self.assertEqual(events[0], ReasoningDeltaEvent(text="Plan"))
        self.assert_shape(events, "Looking", ["tu-1"])
        self.assertTrue(streamer.managers[0].stream.closed)
        self.assertEqual(streamer.call_args.kwargs["cache_control"], {"type": "ephemeral"})

    async def test_gemini_parts_across_chunks_keep_local_call_ids(self) -> None:
        def chunk(*parts: google_types.Part, finish: Any = None, usage: Any = None) -> NS:
            return NS(candidates=[NS(content=google_types.Content(role="model", parts=list(parts)),
                                     finish_reason=finish)],
                      usage_metadata=usage, model_version="m", response_id="r")

        chunks = [
            chunk(google_types.Part(text="Look")),
            chunk(google_types.Part(text="ing")),
            chunk(google_types.Part(function_call=google_types.FunctionCall(name="lookup", args={"q": "c"}),
                                    thought_signature=b"\x01"),
                  finish=google_types.FinishReason.STOP,
                  usage=NS(prompt_token_count=4, candidates_token_count=3)),
        ]
        generate = AsyncMock(return_value=FakeStream(chunks))
        adapter = GeminiAdapter(native_tools=True, client_factory=lambda **_: NS(
            aio=NS(models=NS(generate_content_stream=generate), aclose=AsyncMock()), close=lambda: None))
        events = await collect(adapter.stream(request("google"), KEY))
        call_id = next(event.call.id for event in events if isinstance(event, ToolCallEvent))
        self.assertTrue(call_id.startswith("gemini-local-"))
        self.assert_shape(events, "Looking", [call_id])
        replay = events[-1].response.message.provider_state.data["content"]["parts"]
        self.assertEqual(len(replay), 3)
        self.assertNotIn("id", replay[2]["function_call"])

    async def test_chat_tool_call_fragments_join_and_reasoning_streams(self) -> None:
        def chunk(delta: NS, finish: str | None = None, usage: Any = None) -> NS:
            return NS(choices=[NS(index=0, delta=delta, finish_reason=finish)], usage=usage, model="m")

        stream = FakeStream([
            chunk(NS(content=None, tool_calls=None, reasoning_content="Hmm")),
            chunk(NS(content="Look", tool_calls=None)),
            chunk(NS(content="ing", tool_calls=[NS(index=0, id="c1", function=NS(name="look", arguments='{"q"'))])),
            chunk(NS(content=None, tool_calls=[NS(index=0, id=None, function=NS(name="up", arguments=': "c"}'))])),
            chunk(NS(content=None, tool_calls=None), finish="tool_calls"),
            NS(choices=[], usage=NS(prompt_tokens=3, completion_tokens=4), model="m"),
        ], request_id="req-9")
        create = AsyncMock(return_value=stream)
        adapter = KISSKIAdapter(native_tools=True, client_factory=lambda **_: NS(
            chat=NS(completions=NS(create=create)), close=AsyncMock()))
        events = await collect(adapter.stream(request("kisski"), KEY))
        self.assertEqual(events[0], ReasoningDeltaEvent(text="Hmm"))
        self.assert_shape(events, "Looking", ["c1"])
        final = events[-1].response
        self.assertEqual((final.message.tool_calls[0].name, final.message.tool_calls[0].arguments),
                         ("lookup", {"q": "c"}))
        self.assertEqual((final.usage.output_tokens, final.request_id), (4, "req-9"))
        self.assertEqual(create.call_args.kwargs["stream_options"], {"include_usage": True})


class ServiceStreamTests(unittest.IsolatedAsyncioTestCase):
    def blocking_openai(self) -> tuple[OpenAIAdapter, FakeStream, AsyncMock, asyncio.Event]:
        reached = asyncio.Event()

        async def never() -> Any:
            reached.set()
            await asyncio.Future()

        stream = FakeStream([NS(type="response.output_text.delta", delta="Part"), never])
        close = AsyncMock()
        adapter = OpenAIAdapter(client_factory=lambda **_: NS(
            responses=NS(create=AsyncMock(return_value=stream)), close=close))
        return adapter, stream, close, reached

    def plain(self) -> CompletionRequest:
        return request("openai").model_copy(update={"tools": ()})

    async def test_cancelling_the_reader_closes_the_provider_stream(self) -> None:
        adapter, stream, close, reached = self.blocking_openai()
        service = CompletionService(adapter)
        received: list[Any] = []
        first = asyncio.Event()

        async def read() -> None:
            async for event in service.stream(self.plain(), KEY):
                received.append(event)
                first.set()

        task = asyncio.create_task(read())
        await first.wait()
        await reached.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(received, [TextDeltaEvent(text="Part")])
        self.assertTrue(stream.closed)
        close.assert_awaited_once()

    async def test_closing_the_stream_early_closes_the_provider_stream(self) -> None:
        adapter, stream, close, _ = self.blocking_openai()
        events = CompletionService(adapter).stream(self.plain(), KEY)
        self.assertEqual(await events.__anext__(), TextDeltaEvent(text="Part"))
        await events.aclose()  # type: ignore[attr-defined]
        self.assertTrue(stream.closed)
        close.assert_awaited_once()

    async def test_deadline_closes_the_provider_stream(self) -> None:
        adapter, stream, close, _ = self.blocking_openai()
        with self.assertRaises(DeadlineExceededError):
            await CompletionService(adapter).complete(self.plain(), KEY, deadline_seconds=0.05)
        self.assertTrue(stream.closed)
        close.assert_awaited_once()

    async def test_failure_after_the_first_event_is_not_retried(self) -> None:
        create = AsyncMock(side_effect=lambda **_: FakeStream([
            NS(type="response.output_text.delta", delta="Part"),
            NS(type="response.failed", response=NS(error=NS(code="server_error"))),
        ]))
        adapter = OpenAIAdapter(client_factory=lambda **_: NS(responses=NS(create=create), close=AsyncMock()))
        service = CompletionService(adapter, policy=RetryPolicy(3, 5, 0, 0))
        with self.assertRaises(UnavailableError):
            await collect(service.stream(self.plain(), KEY))
        self.assertEqual(create.await_count, 1)

        create.side_effect = [UnavailableError("open failed"), FakeStream(openai_events(openai_raw()))]
        create.reset_mock()
        events = await collect(service.stream(self.plain(), KEY))
        self.assertEqual(create.await_count, 2)
        self.assertIsInstance(events[-1], ResponseEvent)

    async def test_complete_is_the_final_stream_event(self) -> None:
        create = AsyncMock(side_effect=lambda **_: FakeStream(openai_events(openai_raw())))
        service = CompletionService(OpenAIAdapter(native_tools=True, client_factory=lambda **_: NS(
            responses=NS(create=create), close=AsyncMock())))
        streamed = (await collect(service.stream(request("openai"), KEY)))[-1].response
        completed = await service.complete(request("openai"), KEY)
        self.assertEqual(streamed.message, completed.message)

    async def test_adapters_without_streaming_and_tool_emulation_yield_whole_events(self) -> None:
        reply = Message(role="assistant", content='Sure ```gta-tools\n[{"id": "e1", "name": "lookup", '
                                                   '"arguments": {}}]\n```')
        from gta.completion import CompletionResponse

        adapter = MockAdapter([CompletionResponse(message=reply)])
        emulated = request("fixture").model_copy(update={"connection_mode": "mock", "tool_mode": "emulated"})
        events = await collect(CompletionService(adapter).stream(emulated))
        self.assertEqual([event.type for event in events], ["text_delta", "tool_call", "usage", "response"])
        self.assertEqual(events[0].text, "Sure")

    def test_events_round_trip_as_json(self) -> None:
        for event in (TextDeltaEvent(text="a"), ReasoningDeltaEvent(text="b"),
                      UsageEvent(usage={"input_tokens": 1})):
            self.assertEqual(COMPLETION_EVENT.validate_json(COMPLETION_EVENT.dump_json(event)), event)


if __name__ == "__main__":
    unittest.main()
