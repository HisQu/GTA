"""Prompt-cache prefixes and cache usage for every API provider, offline.

A provider caches the start of a request. Two consecutive requests of one
conversation must therefore send byte-identical instructions, tools, earlier
messages and provider state, with nothing that varies per call before the new turn.
"""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import AsyncMock

from anthropic.types import TextBlock, ThinkingBlock
from google.genai import types as google_types
from openai.types.responses import (
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)

from gta.completion import (
    CompletionRequest,
    CompletionResponse,
    Credentials,
    InvalidRequestError,
    Message,
    ToolDefinition,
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
TOOLS = (
    ToolDefinition(name="search", description="Search the corpus",
                   parameters={"type": "object", "properties": {"q": {"type": "string"}}}),
    ToolDefinition(name="fetch", description="Fetch one record",
                   parameters={"type": "object", "properties": {"id": {"type": "string"}}}),
)


def conversation(provider: str, *, cache_key: str | None = None) -> CompletionRequest:
    return CompletionRequest(
        provider=provider, model="exact-model", tools=TOOLS, prompt_cache_key=cache_key,
        messages=(
            Message(role="system", content="You classify archival records."),
            Message(role="developer", content="Answer in one sentence."),
            Message(role="user", content="Which record is first?"),
        ),
    )


def continued(first: CompletionRequest, reply: CompletionResponse) -> CompletionRequest:
    return first.model_copy(update={"messages": (
        *first.messages, reply.message, Message(role="user", content="And the second?"),
    )})


def canonical(value: Any) -> bytes:
    def plain(item: Any) -> Any:
        if hasattr(item, "model_dump"):
            return item.model_dump(mode="json", exclude_none=True)
        if isinstance(item, dict):
            return {key: plain(nested) for key, nested in item.items()}
        if isinstance(item, (list, tuple)):
            return [plain(nested) for nested in item]
        return item

    return json.dumps(plain(value), ensure_ascii=False).encode()


class PrefixAssertions(unittest.IsolatedAsyncioTestCase):
    def assert_stable_prefix(
        self, first: dict[str, Any], second: dict[str, Any], history_key: str,
        *, history: Any = None, second_history: Any = None,
    ) -> None:
        """Everything but the history is identical; the first history is a prefix."""
        first_history = first[history_key] if history is None else history
        later_history = second[history_key] if second_history is None else second_history
        self.assertEqual(
            canonical({k: v for k, v in first.items() if k != history_key}),
            canonical({k: v for k, v in second.items() if k != history_key}),
        )
        self.assertEqual(canonical(list(later_history)[:len(first_history)]), canonical(first_history))
        self.assertGreater(len(later_history), len(first_history))


class OpenAIPromptCacheTests(PrefixAssertions):
    def adapter(self, create: AsyncMock) -> OpenAIAdapter:
        return OpenAIAdapter(native_tools=True,
                             client_factory=lambda **_: NS(responses=NS(create=create), close=AsyncMock()))

    def raw(self, *, usage: Any = None, incomplete: str | None = None, output: list[Any] | None = None) -> NS:
        return NS(
            output=output if output is not None else [
                ResponseReasoningItem(id="rs-1", type="reasoning", summary=[], encrypted_content="opaque"),
                ResponseOutputMessage(id="msg-1", type="message", role="assistant", status="completed",
                                      content=[ResponseOutputText(type="output_text", text="The charter.",
                                                                  annotations=[])]),
            ],
            usage=usage, model="exact-model", _request_id="req", id="resp-1",
            status="incomplete" if incomplete else "completed",
            incomplete_details=NS(reason=incomplete) if incomplete else None,
        )

    async def test_consecutive_requests_share_a_byte_identical_prefix(self) -> None:
        create = openai_create(self.raw())
        adapter = self.adapter(create)
        first = conversation("openai", cache_key="thread-7")
        reply = await adapter.complete(first, KEY)
        await adapter.complete(continued(first, reply), KEY)
        sent_first, sent_second = (call.kwargs for call in create.call_args_list)
        self.assert_stable_prefix(sent_first, sent_second, "input")
        self.assertEqual([item["role"] for item in sent_first["input"][:2]], ["developer", "developer"])
        self.assertNotIn("instructions", sent_first)
        self.assertEqual(sent_first["prompt_cache_key"], "thread-7")
        self.assertEqual((sent_first["store"], sent_first["include"]),
                         (False, ["reasoning.encrypted_content"]))
        self.assertEqual(sent_second["input"][3]["encrypted_content"], "opaque")

    async def test_cache_and_reasoning_usage_are_mapped(self) -> None:
        usage = NS(input_tokens=2000, output_tokens=300,
                   input_tokens_details=NS(cached_tokens=1536, cache_write_tokens=256),
                   output_tokens_details=NS(reasoning_tokens=120))
        result = await self.adapter(openai_create(self.raw(usage=usage))).complete(
            conversation("openai"), KEY)
        self.assertEqual(
            (result.usage.input_tokens, result.usage.cached_input_tokens,
             result.usage.cache_write_input_tokens, result.usage.reasoning_tokens),
            (2000, 1536, 256, 120),
        )
        unreported = NS(input_tokens=10, output_tokens=2, input_tokens_details=None,
                        output_tokens_details=None)
        result = await self.adapter(openai_create(self.raw(usage=unreported))).complete(
            conversation("openai"), KEY)
        self.assertIsNone(result.usage.cache_write_input_tokens)
        self.assertNotIn("cache_write_input_tokens", result.usage.to_dict())

    async def test_refused_encrypted_reasoning_is_retried_once_and_remembered(self) -> None:
        class BadRequestError(Exception):
            status_code = 400
            param = "include"

        create = openai_create(BadRequestError(), self.raw())
        adapter = self.adapter(create)
        await adapter.complete(conversation("openai"), KEY)
        await adapter.complete(conversation("openai"), KEY)
        includes = ["include" in call.kwargs for call in create.call_args_list]
        self.assertEqual(includes, [True, False, False])

        class OtherBadRequest(Exception):
            status_code = 400
            param = "tools"

        other = openai_create(OtherBadRequest())
        with self.assertRaises(InvalidRequestError):
            await self.adapter(other).complete(conversation("openai"), KEY)
        self.assertEqual(other.await_count, 1)


class AnthropicPromptCacheTests(PrefixAssertions):
    async def test_automatic_caching_and_unchanged_thinking_replay(self) -> None:
        raw = NS(content=[ThinkingBlock(type="thinking", thinking="check dates", signature="sig"),
                          TextBlock(type="text", text="The charter.")],
                 usage=NS(input_tokens=40, output_tokens=9, cache_read_input_tokens=1800,
                          cache_creation_input_tokens=248),
                 stop_reason="end_turn", model="exact-model", id="msg")
        create = anthropic_stream(raw)
        adapter = AnthropicAdapter(native_tools=True,
                                   client_factory=lambda **_: NS(messages=NS(stream=create), close=AsyncMock()))
        first = conversation("anthropic")
        reply = await adapter.complete(first, KEY)
        await adapter.complete(continued(first, reply), KEY)
        sent_first, sent_second = (call.kwargs for call in create.call_args_list)
        self.assert_stable_prefix(sent_first, sent_second, "messages")
        self.assertEqual(sent_first["cache_control"], {"type": "ephemeral"})
        self.assertEqual(list(sent_first)[:4], ["model", "max_tokens", "cache_control", "tools"])
        self.assertEqual(sent_second["messages"][1]["content"][0]["signature"], "sig")
        self.assertEqual(
            (reply.usage.input_tokens, reply.usage.cached_input_tokens, reply.usage.cache_write_input_tokens),
            (2088, 1800, 248),
        )


class GeminiPromptCacheTests(PrefixAssertions):
    async def test_implicit_cache_prefix_and_thought_usage(self) -> None:
        part = google_types.Part(function_call=google_types.FunctionCall(name="search", args={"q": "charter"}),
                                 thought_signature=b"\x01\x02")
        raw = NS(candidates=[NS(content=google_types.Content(role="model", parts=[part]), finish_reason="STOP")],
                 usage_metadata=NS(prompt_token_count=5000, candidates_token_count=20,
                                   cached_content_token_count=4096, thoughts_token_count=80),
                 model_version="exact-model", response_id="r")
        generate = gemini_stream(raw)
        client = NS(aio=NS(models=NS(generate_content_stream=generate), aclose=AsyncMock()), close=lambda: None)
        adapter = GeminiAdapter(native_tools=True, client_factory=lambda **_: client)
        first = conversation("google")
        reply = await adapter.complete(first, KEY)
        second = continued(first, reply).model_copy(update={"messages": (
            *first.messages, reply.message,
            Message(role="tool", content="found", tool_call_id=reply.message.tool_calls[0].id),
        )})
        await adapter.complete(second, KEY)
        await adapter.complete(second, KEY)
        sent_first, sent_second, sent_again = (call.kwargs for call in generate.call_args_list)
        self.assert_stable_prefix(sent_first, sent_second, "contents")
        self.assertEqual(canonical(sent_second), canonical(sent_again))
        self.assertIsNone(sent_second["contents"][1].parts[0].function_call.id)
        self.assertEqual(sent_second["contents"][1].parts[0].thought_signature, b"\x01\x02")
        self.assertEqual(
            (reply.usage.input_tokens, reply.usage.cached_input_tokens,
             reply.usage.output_tokens, reply.usage.reasoning_tokens),
            (5000, 4096, 100, 80),
        )

    async def test_missing_cached_count_in_reported_metadata_is_zero(self) -> None:
        raw = NS(candidates=[NS(content=google_types.Content(role="model", parts=[
                     google_types.Part(text="ok")]), finish_reason=google_types.FinishReason.STOP)],
                 usage_metadata=NS(prompt_token_count=10, candidates_token_count=2),
                 model_version="m", response_id="r")
        client = NS(aio=NS(models=NS(generate_content_stream=gemini_stream(raw)), aclose=AsyncMock()),
                    close=lambda: None)
        result = await GeminiAdapter(client_factory=lambda **_: client).complete(
            conversation("google").model_copy(update={"tools": ()}), KEY)
        self.assertEqual((result.usage.cached_input_tokens, result.usage.reasoning_tokens), (0, 0))
        self.assertEqual(result.finish_reason, "STOP")


class ChatCompletionsPromptCacheTests(PrefixAssertions):
    async def test_prefix_and_optional_cached_tokens(self) -> None:
        raw = NS(choices=[NS(message=NS(content="The charter.", tool_calls=None), finish_reason="stop")],
                 usage=NS(prompt_tokens=900, completion_tokens=12,
                          prompt_tokens_details=NS(cached_tokens=640),
                          completion_tokens_details=NS(reasoning_tokens=5)),
                 model="exact-model", _request_id="req")
        create = chat_create(raw)
        adapter = KISSKIAdapter(native_tools=True, client_factory=lambda **_: NS(
            chat=NS(completions=NS(create=create)), close=AsyncMock()))
        first = conversation("kisski", cache_key="ignored-by-chat-completions")
        reply = await adapter.complete(first, KEY)
        await adapter.complete(continued(first, reply), KEY)
        sent_first, sent_second = (call.kwargs for call in create.call_args_list)
        self.assert_stable_prefix(sent_first, sent_second, "messages")
        self.assertNotIn("prompt_cache_key", sent_first)
        self.assertEqual((reply.usage.cached_input_tokens, reply.usage.reasoning_tokens), (640, 5))


if __name__ == "__main__":
    unittest.main()
