"""Boundary regressions for the provider-neutral completion service."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

from gta.completion import (
    CompletionRequest,
    CompletionResponse,
    CompletionService,
    InvalidRequestError,
    Message,
    MockAdapter,
    ProviderRequestTimeoutError,
    RetryPolicy,
    SessionState,
    ToolDefinition,
    UnavailableError,
    request_from_dict,
    response_from_dict,
)
from gta.completion.providers import AnthropicAdapter, KISSKIAdapter
from gta.completion.service import Credentials


def request() -> CompletionRequest:
    return CompletionRequest(
        provider="mock",
        model="future/model",
        connection_mode="mock",
        messages=(Message(role="user", content="hello"),),
    )


class CompletionReviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_malformed_provider_response_is_not_retried(self) -> None:
        create = AsyncMock(return_value=NS(choices=[]))
        adapter = KISSKIAdapter(
            client_factory=lambda **_: NS(
                chat=NS(completions=NS(create=create)),
                close=AsyncMock(),
            )
        )
        service = CompletionService(
            adapter,
            policy=RetryPolicy(
                max_attempts=3,
                timeout_seconds=1,
                initial_delay_seconds=0,
                max_delay_seconds=0,
            ),
        )
        api_request = request().model_copy(
            update={
                "provider": "kisski",
                "connection_mode": "api",
            }
        )
        with self.assertRaises(InvalidRequestError):
            await service.complete(api_request, Credentials(api_key="fake"))
        create.assert_awaited_once()

    async def test_sdk_timeout_remains_distinct_from_unavailability(self) -> None:
        class SDKTimeout(Exception):
            pass

        create = AsyncMock(side_effect=SDKTimeout("possibly sensitive"))
        adapter = KISSKIAdapter(
            client_factory=lambda **_: NS(
                chat=NS(completions=NS(create=create)),
                close=AsyncMock(),
            )
        )
        service = CompletionService(
            adapter,
            policy=RetryPolicy(
                max_attempts=3,
                timeout_seconds=1,
                initial_delay_seconds=0,
                max_delay_seconds=0,
            ),
        )
        api_request = request().model_copy(
            update={
                "provider": "kisski",
                "connection_mode": "api",
            }
        )
        with self.assertRaises(ProviderRequestTimeoutError) as raised:
            await service.complete(api_request, Credentials(api_key="fake"))
        self.assertNotIn("possibly sensitive", str(raised.exception))

    async def test_anthropic_usage_keeps_unknown_total_input_unknown(self) -> None:
        raw = NS(
            content=[NS(type="text", text="done")],
            usage=NS(cache_read_input_tokens=7, output_tokens=2),
            stop_reason="end_turn",
            model="model",
            id="response",
        )
        adapter = AnthropicAdapter(
            client_factory=lambda **_: NS(
                messages=NS(create=AsyncMock(return_value=raw)),
                close=AsyncMock(),
            )
        )
        api_request = request().model_copy(
            update={
                "provider": "anthropic",
                "connection_mode": "api",
            }
        )
        result = await adapter.complete(api_request, Credentials(api_key="fake"))
        self.assertIsNone(result.usage.input_tokens)
        self.assertEqual(result.usage.cached_input_tokens, 7)

    async def test_wire_schema_version_rejects_boolean(self) -> None:
        with self.assertRaises(ValueError):
            request_from_dict(
                {
                    "schema_version": True,
                    "provider": "mock",
                    "model": "future/model",
                    "messages": [{"role": "user", "content": "hello"}],
                }
            )
        with self.assertRaises(ValueError):
            response_from_dict(
                {
                    "schema_version": True,
                    "message": {"role": "assistant", "content": "hello"},
                }
            )

    async def test_retry_deadline_uses_capped_delay(self) -> None:
        result = CompletionResponse(message=Message(role="assistant", content="done"))
        adapter = MockAdapter([UnavailableError("temporary"), result])
        service = CompletionService(
            adapter,
            policy=RetryPolicy(
                max_attempts=2,
                timeout_seconds=1,
                initial_delay_seconds=10,
                max_delay_seconds=0,
            ),
        )
        self.assertEqual(await service.complete(request()), result)
        self.assertEqual(len(adapter.requests), 2)

    async def test_invalid_adapter_response_cannot_cross_service_boundary(self) -> None:
        class MalformedAdapter:
            async def complete(self, request, credentials):
                return {"message": {"role": "assistant", "content": "unchecked"}}

            async def close(self):
                pass

        service = CompletionService(MalformedAdapter())
        with self.assertRaises(InvalidRequestError):
            await service.complete(request())

    async def test_plain_text_emulation_does_not_return_unusable_native_session(
        self,
    ) -> None:
        transport_session = SessionState(
            version=1,
            provider="mock",
            model="future/model",
            connection_mode="mock",
            data={"native_cursor": "opaque"},
        )
        adapter = MockAdapter(
            [
                CompletionResponse(
                    message=Message(role="assistant", content="No tool needed"),
                    session=transport_session,
                )
            ]
        )
        emulated = request().model_copy(
            update={
                "tool_mode": "emulated",
                "tools": (
                    ToolDefinition(
                        name="lookup",
                        description="Lookup",
                        parameters={"type": "object"},
                    ),
                ),
            }
        )
        result = await CompletionService(adapter).complete(emulated)
        self.assertIsNone(result.session)


if __name__ == "__main__":
    unittest.main()
