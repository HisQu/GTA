"""GTA owns transport policy: defaults per provider, optional overrides, caller deadlines."""

import asyncio
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gta.completion import (
    CompletionLimiter,
    CompletionRequest,
    CompletionResponse,
    CompletionService,
    Credentials,
    DeadlineExceededError,
    InvalidRequestError,
    Message,
    MockAdapter,
    ProviderRequestTimeoutError,
    RetryPolicy,
    UnavailableError,
    default_retry_policy,
    shared_limiter,
)
from gta.completion.providers import (
    API_ADAPTERS,
    KISSKIAdapter,
    create_api_completion_service,
)
from tests.support.provider_streams import FakeStream, chat_chunks

PROVIDERS = Path(__file__).resolve().parents[1] / "src" / "gta" / "completion" / "providers"


def request(provider="kisski", mode="api", temperature=None):
    return CompletionRequest(
        provider=provider,
        model="gemma-4-31b-it",
        messages=(Message(role="user", content="hello"),),
        connection_mode=mode,
        temperature=temperature,
    )


def answer(text="done"):
    return CompletionResponse(message=Message(role="assistant", content=text))


class SlowAdapter:
    def __init__(self, seconds):
        self.seconds, self.calls = seconds, 0

    async def complete(self, req, credentials):
        self.calls += 1
        await asyncio.sleep(self.seconds)
        return answer()

    async def close(self):
        pass


class DefaultPolicyTests(unittest.TestCase):
    def test_api_providers_get_gta_defaults_and_kisski_stays_configurable(self):
        kisski = default_retry_policy("kisski")
        self.assertEqual(kisski.request_timeout_seconds, 360.0)
        self.assertEqual(kisski.timeout_seconds, 720.0)
        for provider in ("openai", "anthropic", "google"):
            self.assertEqual(default_retry_policy(provider).request_timeout_seconds, 300.0)
        with mock.patch.dict("os.environ", {"KISSKI_TIMEOUT_SECONDS": "900"}):
            self.assertEqual(default_retry_policy("kisski").request_timeout_seconds, 900.0)
        with mock.patch.dict("os.environ", {"KISSKI_TIMEOUT_SECONDS": "inf"}):
            self.assertEqual(default_retry_policy("kisski").request_timeout_seconds, 360.0)

    def test_local_modes_and_unknown_providers_keep_their_own_deadlines(self):
        self.assertIsNone(default_retry_policy("openai", "codex").request_timeout_seconds)
        self.assertIsNone(default_retry_policy("unknown").request_timeout_seconds)
        with self.assertRaises(ValueError):
            RetryPolicy(request_timeout_seconds=0)

    def test_no_adapter_hard_codes_a_timeout(self):
        literal = re.compile(r"timeout(?:_seconds)?\s*[=:]\s*[\"']?\d")
        for source in PROVIDERS.glob("*.py"):
            self.assertIsNone(literal.search(source.read_text(encoding="utf-8")), source.name)


class ServicePolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_service_without_policy_uses_the_request_providers_default(self):
        service = CompletionService(MockAdapter([answer()]))
        self.assertEqual(service.policy_for(request()), default_retry_policy("kisski"))
        override = RetryPolicy(1, 5)
        self.assertIs(CompletionService(MockAdapter([]), policy=override).policy_for(request()), override)

    async def test_per_attempt_limit_stops_a_slow_call_without_retrying_it(self):
        adapter = SlowAdapter(1.0)
        service = CompletionService(
            adapter, policy=RetryPolicy(3, 5, 0, 0, request_timeout_seconds=0.05)
        )
        with self.assertRaises(ProviderRequestTimeoutError) as raised:
            await service.complete(request())
        self.assertNotIsInstance(raised.exception, DeadlineExceededError)
        self.assertEqual(raised.exception.timeout_seconds, 0.05)
        self.assertEqual(adapter.calls, 1)

    async def test_a_shorter_caller_deadline_wins_and_is_named(self):
        service = CompletionService(SlowAdapter(1.0), policy=RetryPolicy(1, 5))
        with self.assertRaises(DeadlineExceededError) as raised:
            await service.complete(request(), deadline_seconds=0.05)
        self.assertEqual(raised.exception.timeout_seconds, 0.05)
        with self.assertRaises(ValueError):
            await service.complete(request(), deadline_seconds=0)
        fast = CompletionService(MockAdapter([answer("ok")]), policy=RetryPolicy(1, 5))
        response = await fast.complete(request(), deadline_seconds=1)
        self.assertEqual(response.message.content, "ok")

    async def test_retries_stop_at_the_caller_deadline(self):
        adapter = MockAdapter([UnavailableError("busy"), answer()])
        service = CompletionService(adapter, policy=RetryPolicy(3, 5, 0.5, 0.5))
        with self.assertRaises(UnavailableError):
            await service.complete(request(), deadline_seconds=0.2)
        self.assertEqual(len(adapter.requests), 1)


class FactoryTests(unittest.TestCase):
    def test_factory_builds_each_api_provider_with_optional_overrides(self):
        for provider, adapter_type in API_ADAPTERS.items():
            service = create_api_completion_service(provider)
            self.assertIsInstance(service.adapter, adapter_type)
            self.assertIsNone(service.policy)
        override = RetryPolicy(1, 30, request_timeout_seconds=10)
        service = create_api_completion_service(
            "kisski", policy=override, client_timeout_seconds=20
        )
        self.assertIs(service.policy, override)
        self.assertEqual(service.adapter.client_timeout_seconds, 20.0)
        with self.assertRaises(InvalidRequestError):
            create_api_completion_service("unknown")
        with self.assertRaises(ValueError):
            KISSKIAdapter(client_timeout_seconds=float("nan"))


class SharedLimiterAndWrapTests(unittest.IsolatedAsyncioTestCase):
    async def test_services_on_one_loop_share_a_limiter_unless_given_their_own(self):
        first = create_api_completion_service("kisski")
        second = create_api_completion_service("openai")
        self.assertIs(first.limiter, second.limiter)
        self.assertIs(first.limiter, shared_limiter())
        own = CompletionLimiter(2)
        self.assertIs(create_api_completion_service("kisski", limiter=own).limiter, own)

    async def test_wrap_puts_the_callers_adapter_around_gtas_and_is_closed(self):
        events = []

        class Wrapper:
            def __init__(self, inner):
                self.inner = inner

            async def complete(self, req, credentials):
                events.append("before")
                return await self.inner.complete(req, credentials)

            async def close(self):
                events.append("closed")
                await self.inner.close()

        service = create_api_completion_service("kisski", wrap=Wrapper)
        self.assertIsInstance(service.adapter, Wrapper)
        self.assertIsInstance(service.adapter.inner, KISSKIAdapter)
        await service.close()
        self.assertEqual(events, ["closed"])


class SeparateLoopTests(unittest.TestCase):
    def test_each_event_loop_gets_its_own_shared_limiter(self):
        async def current():
            return shared_limiter()

        self.assertIsNot(asyncio.run(current()), asyncio.run(current()))
        # Without a running loop the factory still works, with a service-local limiter.
        self.assertIsNotNone(create_api_completion_service("kisski").limiter)


class KisskiSamplingTests(unittest.IsolatedAsyncioTestCase):
    async def complete(self, req):
        made, sent = [], []

        async def create(**params):
            sent.append(params)
            return FakeStream(chat_chunks(NS(
                choices=[NS(message=NS(content="ok", tool_calls=None), finish_reason="stop")],
                usage=None,
                model=req.model,
            )))

        def factory(**kwargs):
            made.append(kwargs)
            async def close():
                pass

            return NS(chat=NS(completions=NS(create=create)), close=close)

        adapter = KISSKIAdapter(client_factory=factory, client_timeout_seconds=42)
        response = await adapter.complete(req, Credentials(api_key="k"))
        return made[0], sent[0], response

    async def test_model_defaults_apply_when_the_request_leaves_sampling_open(self):
        client, params, response = await self.complete(request())
        self.assertEqual(client["timeout"], 42.0)
        self.assertEqual((params["temperature"], params["top_p"]), (1.0, 0.95))
        self.assertEqual(response.sampling.source, "model_default")
        self.assertEqual((response.sampling.temperature, response.sampling.top_p), (1.0, 0.95))

    async def test_an_explicit_temperature_is_sent_and_reported_as_requested(self):
        _, params, response = await self.complete(request(temperature=0.0))
        self.assertEqual(params["temperature"], 0.0)
        self.assertNotIn("top_p", params)
        self.assertEqual((response.sampling.source, response.sampling.temperature), ("request", 0.0))


if __name__ == "__main__":
    unittest.main()
