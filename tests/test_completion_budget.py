"""Output budgets ported from #22 and overflow refit ported from #21."""

from __future__ import annotations

import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

from gta.completion import (
    CompletionRequest,
    CompletionResponse,
    CompletionService,
    ContextTooLongError,
    Credentials,
    Message,
    MockAdapter,
    OutputBudgetPolicy,
    RetryPolicy,
    output_budget,
    request_from_dict,
)
from gta.completion.providers import KISSKIAdapter
from tests.support.provider_streams import chat_create

_VLLM_OVERFLOW = (
    "This model's maximum context length is 32,768 tokens. However, you requested "
    "16384 output tokens and your prompt contains at least 20,000 input tokens, for "
    "a total of at least 36384 tokens."
)


def budget_request(**updates: object) -> CompletionRequest:
    base = CompletionRequest(
        provider="kisski", model="m", connection_mode="mock",
        messages=(Message(role="user", content="hello"),),
    )
    return base.model_copy(update=updates)


def answer() -> CompletionResponse:
    return CompletionResponse(message=Message(role="assistant", content="ok"))


class OutputBudgetTests(unittest.TestCase):
    def test_cap_is_minimum_of_configured_cap_and_window_room(self) -> None:
        tight = output_budget(configured_cap=8_000, context_window_tokens=10_000,
                              prompt_tokens=4_000, safety_margin_tokens=1_000)
        self.assertEqual((tight.effective_cap, tight.source), (5_000, "context_window"))
        loose = output_budget(configured_cap=2_000, context_window_tokens=10_000,
                              prompt_tokens=4_000, safety_margin_tokens=1_000)
        self.assertEqual((loose.effective_cap, loose.source), (2_000, "configured"))
        uncapped = output_budget(configured_cap=None, context_window_tokens=10_000,
                                 prompt_tokens=4_000, safety_margin_tokens=0)
        self.assertEqual(uncapped.effective_cap, 6_000)

    def test_unknown_window_or_prompt_gives_no_window_cap(self) -> None:
        for window, prompt in ((None, 4_000), (10_000, None), (None, None)):
            with self.subTest(window=window, prompt=prompt):
                kept = output_budget(configured_cap=3_000, context_window_tokens=window,
                                     prompt_tokens=prompt, safety_margin_tokens=1_000)
                self.assertEqual((kept.effective_cap, kept.source), (3_000, "configured"))
                none = output_budget(configured_cap=None, context_window_tokens=window,
                                     prompt_tokens=prompt, safety_margin_tokens=1_000)
                self.assertEqual((none.effective_cap, none.source), (None, "none"))

    def test_prompt_without_room_fails_with_measured_facts(self) -> None:
        with self.assertRaises(ContextTooLongError) as raised:
            output_budget(configured_cap=None, context_window_tokens=5_000,
                          prompt_tokens=4_500, safety_margin_tokens=500)
        self.assertEqual(raised.exception.prompt_tokens, 4_500)

    def test_policy_round_trips_and_is_absent_when_unset(self) -> None:
        plain = budget_request()
        self.assertNotIn("output_budget", plain.to_dict())
        budgeted = budget_request(output_budget=OutputBudgetPolicy(
            context_window_tokens=10_000, prompt_tokens=100))
        self.assertEqual(request_from_dict(budgeted.to_dict()), budgeted)


class ServiceBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_service_sends_budgeted_cap_and_records_it(self) -> None:
        adapter = MockAdapter([answer()])
        policy = OutputBudgetPolicy(context_window_tokens=10_000, prompt_tokens=7_000,
                                    safety_margin_tokens=1_000)
        result = await CompletionService(adapter).complete(
            budget_request(max_output_tokens=8_000, output_budget=policy))
        sent = adapter.requests[0]
        self.assertEqual(sent.max_output_tokens, 2_000)
        self.assertIsNone(sent.output_budget)
        self.assertEqual(result.output_budget.effective_cap, 2_000)
        self.assertEqual(result.output_budget.configured_cap, 8_000)

    async def test_prompt_without_room_never_reaches_the_provider(self) -> None:
        adapter = MockAdapter([answer()])
        policy = OutputBudgetPolicy(context_window_tokens=1_000, prompt_tokens=990)
        with self.assertRaises(ContextTooLongError):
            await CompletionService(adapter).complete(budget_request(output_budget=policy))
        self.assertEqual(adapter.requests, [])

    async def test_measured_overflow_is_refitted_once(self) -> None:
        overflow = ContextTooLongError(context_window_tokens=32_768, prompt_tokens=20_000)
        adapter = MockAdapter([overflow, answer()])
        service = CompletionService(adapter, policy=RetryPolicy(3, 5, 0, 0))
        result = await service.complete(budget_request(max_output_tokens=16_384))
        self.assertEqual([r.max_output_tokens for r in adapter.requests], [16_384, 11_744])
        self.assertEqual(result.output_budget.source, "provider_overflow")

        adapter = MockAdapter([overflow, ContextTooLongError(
            context_window_tokens=32_768, prompt_tokens=31_000)])
        with self.assertRaises(ContextTooLongError):
            await CompletionService(adapter, policy=RetryPolicy(3, 5, 0, 0)).complete(
                budget_request(max_output_tokens=16_384))
        self.assertEqual(len(adapter.requests), 2)

    async def test_overflow_without_measurements_or_cap_is_not_retried(self) -> None:
        for request, error in (
            (budget_request(max_output_tokens=16_384), ContextTooLongError()),
            (budget_request(), ContextTooLongError(context_window_tokens=32_768, prompt_tokens=20_000)),
        ):
            adapter = MockAdapter([error, answer()])
            with self.assertRaises(ContextTooLongError):
                await CompletionService(adapter, policy=RetryPolicy(3, 5, 0, 0)).complete(request)
            self.assertEqual(len(adapter.requests), 1)


class MeasuredOverflowTranslationTests(unittest.IsolatedAsyncioTestCase):
    async def test_vllm_overflow_message_yields_numbers_but_no_text(self) -> None:
        class BadRequestError(Exception):
            status_code = 400
            body = {"message": _VLLM_OVERFLOW, "type": "BadRequestError", "code": 400}

        client = NS(chat=NS(completions=NS(create=chat_create(BadRequestError()))),
                    close=AsyncMock())
        adapter = KISSKIAdapter(client_factory=lambda **_: client)
        request = CompletionRequest(provider="kisski", model="m", max_output_tokens=16_384,
                                    messages=(Message(role="user", content="hello"),))
        with self.assertRaises(ContextTooLongError) as raised:
            await adapter.complete(request, Credentials(api_key="k"))
        self.assertEqual(raised.exception.context_window_tokens, 32_768)
        self.assertEqual(raised.exception.prompt_tokens, 20_000)
        self.assertNotIn("prompt contains", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
