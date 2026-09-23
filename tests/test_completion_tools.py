import asyncio

import pytest

from gta.completion.errors import InvalidRequestError, RateLimitedError
from gta.completion.mock import MockAdapter
from gta.completion.models import (
    CompletionRequest,
    CompletionResponse,
    Message,
    ToolDefinition,
    Usage,
)
from gta.completion.service import CompletionService, RetryPolicy


def request(messages=None):
    return CompletionRequest(
        provider="fixture",
        model="fixture",
        connection_mode="mock",
        tool_mode="emulated",
        messages=messages or (Message(role="user", content="Find evidence"),),
        tools=(
            ToolDefinition(
                name="find",
                description="Find source text",
                parameters={"type": "object"},
            ),
        ),
    )


def response(content, **usage):
    return CompletionResponse(
        message=Message(role="assistant", content=content), usage=Usage(**usage)
    )


VALID = '```gta-tools\n[{"id":"c1","name":"find","arguments":{"text":"München"}}]\n```'


def test_emulated_tool_roundtrip_keeps_arguments_and_history():
    async def run():
        adapter = MockAdapter([response(VALID), response("Evidence found")])
        async with CompletionService(adapter) as service:
            first = await service.complete(request())
            assert first.message.tool_calls[0].arguments == {"text": "München"}
            second = await service.complete(
                request(
                    (
                        Message(role="user", content="Find evidence"),
                        first.message,
                        Message(
                            role="tool", tool_call_id="c1", content="Source passage"
                        ),
                    )
                )
            )
            assert second.message.content == "Evidence found"
        assert adapter.closed
        assert not adapter.requests[0].tools
        assert (
            adapter.requests[1].messages[-1].content
            == "Tool result for c1:\nSource passage"
        )
        assert adapter.requests[1].messages[-2].content.endswith("```")

    asyncio.run(run())


def test_one_correction_counts_usage_and_retries_only_failed_transport():
    async def run():
        adapter = MockAdapter(
            [
                response(
                    "```gta-tools broken",
                    input_tokens=5,
                    output_tokens=2,
                    cached_input_tokens=0,
                ),
                RateLimitedError(retry_after=0),
                response(VALID, input_tokens=9, output_tokens=4, cached_input_tokens=0),
            ]
        )
        async with CompletionService(
            adapter, policy=RetryPolicy(initial_delay_seconds=0)
        ) as service:
            result = await service.complete(request())
        assert result.usage == Usage(
            input_tokens=14, output_tokens=6, cached_input_tokens=0
        )
        assert len(adapter.requests) == 3
        assert adapter.requests[1] == adapter.requests[2]
        assert (
            len(adapter.requests[1].messages) == len(adapter.requests[0].messages) + 2
        )

    asyncio.run(run())


@pytest.mark.parametrize(
    "malformed",
    [
        "```gta-tools not json```",
        "```gta-tools []```",
        '```gta-tools [{"id":"x","name":"find","arguments":[]}]```',
        '```gta-tools [{"id":"x","name":"shell","arguments":{}}]```',
        '```gta-tools [{"id":"x","name":"find","arguments":{}},{"id":"x","name":"find","arguments":{}}]```',
    ],
)
def test_repeated_invalid_output_fails_after_exactly_one_correction(malformed):
    async def run():
        adapter = MockAdapter([response(malformed), response(malformed)])
        async with CompletionService(adapter) as service:
            with pytest.raises(InvalidRequestError):
                await service.complete(request())
        assert len(adapter.requests) == 2

    asyncio.run(run())


def test_unknown_usage_remains_unknown_after_correction():
    async def run():
        adapter = MockAdapter(
            [response("```gta-tools broken"), response(VALID, input_tokens=3)]
        )
        async with CompletionService(adapter) as service:
            result = await service.complete(request())
        assert result.usage.input_tokens is None

    asyncio.run(run())
