"""Offline SDK-shape tests for the four API completion adapters."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

from anthropic.types import ThinkingBlock, ToolUseBlock
from google.genai import types as google_types
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)

from gta.completion.errors import (
    AuthenticationError,
    InvalidRequestError,
    RateLimitedError,
)
from gta.completion.models import CompletionRequest, Message, ToolDefinition
from gta.completion.providers import (
    AnthropicAdapter,
    GeminiAdapter,
    KISSKIAdapter,
    OpenAIAdapter,
)
from gta.completion.service import Credentials
from tests.support.provider_streams import (
    anthropic_stream,
    chat_create,
    gemini_stream,
    openai_create,
)


def request(provider: str, *, tools: bool = False) -> CompletionRequest:
    return CompletionRequest(
        provider=provider,
        model="exact-model",
        messages=(Message(role="user", content="find it"),),
        tools=(
            ToolDefinition(
                name="lookup",
                description="Lookup",
                parameters={"type": "object", "properties": {}},
            ),
        )
        if tools
        else (),
    )


class ProviderAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_and_kisski_share_wire_contract_but_not_credentials(
        self,
    ) -> None:
        made = []

        def factory(**kwargs):
            if "base_url" in kwargs:
                client = NS(
                    chat=NS(
                        completions=NS(
                            create=chat_create(
                                NS(
                                    choices=[
                                        NS(
                                            message=NS(content="done", tool_calls=None),
                                            finish_reason="stop",
                                        )
                                    ],
                                    usage=NS(
                                        prompt_tokens=8,
                                        completion_tokens=3,
                                        prompt_tokens_details=NS(cached_tokens=2),
                                    ),
                                    model="served-model",
                                    _request_id="req-1",
                                )
                            )
                        )
                    ),
                    close=AsyncMock(),
                )
            else:
                client = NS(
                    responses=NS(
                        create=openai_create(
                            NS(
                                output=[
                                    ResponseOutputMessage(
                                        id="msg-1",
                                        type="message",
                                        role="assistant",
                                        status="completed",
                                        content=[
                                            ResponseOutputText(
                                                type="output_text",
                                                text="done",
                                                annotations=[],
                                            )
                                        ],
                                    )
                                ],
                                usage=NS(
                                    input_tokens=8,
                                    output_tokens=3,
                                    input_tokens_details=NS(cached_tokens=2),
                                ),
                                model="served-model",
                                _request_id="req-1",
                                status="completed",
                                incomplete_details=None,
                            )
                        )
                    ),
                    close=AsyncMock(),
                )
            made.append((kwargs, client))
            return client

        openai = OpenAIAdapter(client_factory=factory)
        kisski = KISSKIAdapter(client_factory=factory)
        first = await openai.complete(request("openai"), Credentials(api_key="key-A"))
        second = await kisski.complete(request("kisski"), Credentials(api_key="key-B"))
        self.assertEqual(first.usage.cached_input_tokens, 2)
        self.assertEqual(first.provider_model, "served-model")
        self.assertEqual(first.request_id, "req-1")
        for result in (first, second):
            self.assertIsNone(result.runtime_facts.sdk_name)
            self.assertIsNone(result.runtime_facts.sdk_version)
        self.assertEqual(second.message.content, "done")
        self.assertEqual(made[0][0]["api_key"], "key-A")
        self.assertEqual(made[1][0]["api_key"], "key-B")
        self.assertEqual(made[0][0]["max_retries"], 0)
        self.assertIn("academiccloud.de", made[1][0]["base_url"])
        for _, client in made:
            client.close.assert_awaited_once()

    async def test_openai_native_tool_round_trip(self) -> None:
        raw = NS(
            output=[
                ResponseReasoningItem(
                    id="rs-1",
                    type="reasoning",
                    summary=[],
                    encrypted_content="opaque-reasoning",
                ),
                ResponseFunctionToolCall(
                    type="function_call",
                    call_id="call-1",
                    name="lookup",
                    arguments='{"q":"a"}',
                ),
            ],
            usage=None,
            model="exact-model",
            _request_id=None,
            id="response-1",
            status="completed",
            incomplete_details=None,
        )
        create = openai_create(raw)
        adapter = OpenAIAdapter(
            native_tools=True,
            client_factory=lambda **_: NS(
                responses=NS(create=create), close=AsyncMock()
            ),
        )
        result = await adapter.complete(
            request("openai", tools=True), Credentials(api_key="x")
        )
        self.assertEqual(result.message.tool_calls[0].arguments["q"], "a")
        self.assertEqual(create.call_args.kwargs["tools"][0]["name"], "lookup")

        continued = CompletionRequest(
            provider="openai",
            model="exact-model",
            messages=(
                Message(role="system", content="system first"),
                Message(role="developer", content="developer second"),
                Message(role="user", content="find it"),
                result.message,
                Message(role="tool", content="found", tool_call_id="call-1"),
            ),
        )
        await adapter.complete(continued, Credentials(api_key="x"))
        wire = create.call_args.kwargs["input"]
        self.assertEqual(
            [item["role"] for item in wire[:3]], ["developer", "developer", "user"]
        )
        self.assertEqual(
            wire[-1],
            {"type": "function_call_output", "call_id": "call-1", "output": "found"},
        )
        self.assertEqual(wire[-2]["type"], "function_call")
        self.assertEqual(wire[-3]["encrypted_content"], "opaque-reasoning")
        self.assertFalse(create.call_args.kwargs["store"])
        self.assertIn("reasoning.encrypted_content", create.call_args.kwargs["include"])

    async def test_api_mode_key_and_unverified_tools_fail_before_io(self) -> None:
        factory = unittest.mock.Mock()
        adapter = KISSKIAdapter(client_factory=factory)
        with self.assertRaises(AuthenticationError):
            await adapter.complete(request("kisski"), None)
        with self.assertRaises(InvalidRequestError):
            await adapter.complete(
                request("kisski", tools=True), Credentials(api_key="x")
            )
        with self.assertRaises(InvalidRequestError):
            await adapter.complete(
                CompletionRequest(
                    provider="kisski",
                    model="x",
                    connection_mode="local",
                    messages=(Message(role="user", content="hi"),),
                ),
                Credentials(api_key="x"),
            )
        factory.assert_not_called()

    async def test_gemini_uses_async_sdk_and_does_not_execute_tool(self) -> None:
        part = google_types.Part(
            function_call=google_types.FunctionCall(
                id="g1", name="lookup", args={"q": "a"}
            ),
            thought_signature=b"\xfb\xef",
        )
        raw = NS(
            candidates=[
                NS(
                    content=google_types.Content(role="model", parts=[part]),
                    finish_reason="STOP",
                )
            ],
            usage_metadata=NS(
                prompt_token_count=10,
                candidates_token_count=2,
                cached_content_token_count=4,
            ),
            model_version="served-gemini",
            response_id="resp-g",
        )
        generate = gemini_stream(raw)
        aio = NS(models=NS(generate_content_stream=generate), aclose=AsyncMock())
        client = NS(aio=aio, close=unittest.mock.Mock())
        made = []
        adapter = GeminiAdapter(
            native_tools=True,
            client_factory=lambda **kwargs: made.append(kwargs) or client,
        )
        result = await adapter.complete(
            request("google", tools=True), Credentials(api_key="g-key")
        )
        self.assertEqual(result.message.tool_calls[0].id, "g1")
        self.assertEqual(result.usage.cached_input_tokens, 4)
        self.assertEqual(result.provider_model, "served-gemini")
        self.assertIsNone(result.runtime_facts.sdk_name)
        self.assertIsNone(result.runtime_facts.sdk_version)
        self.assertEqual(made[0]["http_options"].retry_options.attempts, 1)
        self.assertTrue(
            generate.call_args.kwargs["config"].automatic_function_calling.disable
        )
        aio.aclose.assert_awaited_once()
        client.close.assert_called_once()

        followup = CompletionRequest(
            provider="google",
            model="exact-model",
            messages=(
                Message(role="system", content="system"),
                Message(role="developer", content="developer"),
                Message(role="user", content="find it"),
                result.message,
                Message(role="tool", content="found", tool_call_id="g1"),
            ),
        )
        await adapter.complete(followup, Credentials(api_key="g-key"))
        sent = generate.call_args.kwargs["contents"]
        self.assertEqual([item.role for item in sent], ["user", "model", "user"])
        self.assertEqual(sent[-2].parts[0].function_call.id, "g1")
        self.assertEqual(sent[-2].parts[0].thought_signature, b"\xfb\xef")
        self.assertEqual(sent[-1].parts[-1].function_response.name, "lookup")
        self.assertEqual(
            generate.call_args.kwargs["config"].system_instruction,
            "system\n\ndeveloper",
        )

    async def test_anthropic_normalizes_cached_usage_and_tool_calls(self) -> None:
        raw = NS(
            content=[
                ThinkingBlock(type="thinking", thinking="plan", signature="sig-1"),
                ToolUseBlock(type="tool_use", id="a1", name="lookup", input={"q": "b"}),
            ],
            usage=NS(
                input_tokens=5,
                output_tokens=2,
                cache_read_input_tokens=7,
                cache_creation_input_tokens=3,
            ),
            stop_reason="tool_use",
            model="served-claude",
            id="msg-1",
        )
        create = anthropic_stream(raw)
        client = NS(messages=NS(stream=create), close=AsyncMock())
        made = []
        adapter = AnthropicAdapter(
            native_tools=True,
            client_factory=lambda **kwargs: made.append(kwargs) or client,
        )
        result = await adapter.complete(
            request("anthropic", tools=True), Credentials(api_key="a-key")
        )
        self.assertEqual(result.usage.input_tokens, 15)
        self.assertIsNone(result.runtime_facts.sdk_name)
        self.assertIsNone(result.runtime_facts.sdk_version)
        self.assertEqual(result.usage.cached_input_tokens, 7)
        self.assertEqual(result.message.tool_calls[0].name, "lookup")
        self.assertEqual(made[0]["max_retries"], 0)
        self.assertEqual(
            create.call_args.kwargs["tools"][0]["input_schema"]["type"], "object"
        )
        client.close.assert_awaited_once()

        followup = CompletionRequest(
            provider="anthropic",
            model="exact-model",
            messages=(
                Message(role="system", content="system"),
                Message(role="developer", content="developer"),
                Message(role="user", content="find it"),
                result.message,
                Message(role="tool", content="found", tool_call_id="a1"),
            ),
        )
        await adapter.complete(followup, Credentials(api_key="a-key"))
        sent = create.call_args.kwargs
        self.assertEqual(sent["system"], "system\n\ndeveloper")
        self.assertEqual(
            [item["role"] for item in sent["messages"]], ["user", "assistant", "user"]
        )
        self.assertEqual(sent["messages"][-1]["content"][0]["tool_use_id"], "a1")
        self.assertEqual(
            sent["messages"][1]["content"][0],
            {"type": "thinking", "thinking": "plan", "signature": "sig-1"},
        )
        self.assertEqual(sent["cache_control"], {"type": "ephemeral"})
        self.assertEqual(result.usage.cache_write_input_tokens, 3)

    async def test_rate_limit_error_is_sanitized_and_retry_after_preserved(
        self,
    ) -> None:
        class SDKRateLimit(Exception):
            status_code = 429
            response = NS(headers={"retry-after": "2"})

        client = NS(
            responses=NS(create=openai_create(SDKRateLimit("secret"))),
            close=AsyncMock(),
        )
        adapter = OpenAIAdapter(client_factory=lambda **_: client)
        with self.assertRaises(RateLimitedError) as raised:
            await adapter.complete(request("openai"), Credentials(api_key="secret"))
        self.assertEqual(raised.exception.retry_after, 2)
        self.assertNotIn("secret", str(raised.exception))
        client.close.assert_awaited_once()

    async def test_cancelled_call_closes_its_client(self) -> None:
        entered = asyncio.Event()

        async def pending(**_: object) -> None:
            entered.set()
            await asyncio.Future()

        client = NS(
            responses=NS(create=AsyncMock(side_effect=pending)), close=AsyncMock()
        )
        adapter = OpenAIAdapter(client_factory=lambda **_: client)
        task = asyncio.create_task(
            adapter.complete(request("openai"), Credentials(api_key="x"))
        )
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        client.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
