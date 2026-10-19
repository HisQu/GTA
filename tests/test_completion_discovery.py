"""Capability discovery cache rules, the tool-use probe and route status, offline."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import AsyncMock

from gta.completion import (
    AuthenticationError,
    CompletionRequest,
    CompletionResponse,
    CompletionService,
    Credentials,
    InvalidRequestError,
    Message,
    MockAdapter,
    RateLimitedError,
    RetryPolicy,
    ToolCall,
)
from gta.completion.discovery import (
    PROBE_TOOL,
    CapabilityDiscovery,
    ListedModel,
    Route,
    RouteStatusBoard,
    list_models,
)
from gta.completion.discovery.listing import listing_of

KEY = Credentials(api_key="sk-fixture-secret")
ROUTE = Route(id="anthropic-personal", provider="anthropic")


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 10, 20, 9, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += timedelta(**delta)


class Lister:
    def __init__(self, *models: ListedModel) -> None:
        self.models = list(models)
        self.calls = 0

    async def __call__(self, provider: str, credentials: Credentials) -> Any:
        self.calls += 1
        return listing_of(self.models)


def tool_reply(called: bool) -> CompletionResponse:
    if called:
        return CompletionResponse(message=Message(role="assistant", tool_calls=(
            ToolCall(id="p1", name=PROBE_TOOL.name, arguments={"value": "ok"}),)))
    return CompletionResponse(message=Message(role="assistant", content="ok"))


class DiscoveryCacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="gta-discovery-"))
        self.clock = Clock()
        self.lister = Lister(ListedModel(id="claude-a", context_window_tokens=200_000,
                                         max_output_tokens=64_000, thinking=True))
        self.probe_outcomes: list[Any] = []
        self.probe_adapters: list[MockAdapter] = []

    def tearDown(self) -> None:
        for path in self.folder.glob("*"):
            path.unlink()
        self.folder.rmdir()

    def make_probe_adapter(self, provider: str) -> MockAdapter:
        adapter = MockAdapter([self.probe_outcomes.pop(0)])
        self.probe_adapters.append(adapter)
        return adapter

    def discovery(self, **overrides: Any) -> CapabilityDiscovery:
        options: dict[str, Any] = {
            "lister": self.lister, "now": self.clock, "gta_version": "0.4.0",
            "adapter_versions": {"anthropic": "anthropic-messages/2"},
            "probe_adapter": self.make_probe_adapter,
        }
        options.update(overrides)
        return CapabilityDiscovery(self.folder, **options)

    async def test_facts_are_reported_cached_and_free_of_secrets(self) -> None:
        discovery = self.discovery()
        first = await discovery.discover(ROUTE, KEY, key_fingerprint="fp-1")
        facts = first.facts_for("claude-a")
        self.assertEqual((facts.context_window_tokens.value, facts.context_window_tokens.source),
                         (200_000, "reported"))
        self.assertEqual(facts.native_tool_calls.source, "unknown")
        self.assertIsNone(facts.native_tool_calls.value)
        self.clock.advance(hours=1)
        again = await self.discovery().discover(ROUTE, KEY, key_fingerprint="fp-1")
        self.assertEqual(again, first)
        self.assertEqual(self.lister.calls, 1)
        stored = b"".join(path.read_bytes() for path in self.folder.glob("*.json"))
        self.assertNotIn(b"sk-fixture-secret", stored)
        self.assertIn(b"fp-1", stored)
        self.assertEqual(discovery.status.latest(ROUTE.id).state, "ok")

    async def test_unchanged_listing_only_refreshes_the_listing_time(self) -> None:
        discovery = self.discovery()
        first = await discovery.discover(ROUTE, KEY, key_fingerprint="fp-1")
        self.clock.advance(days=2)
        later = await discovery.discover(ROUTE, KEY, key_fingerprint="fp-1")
        self.assertEqual(self.lister.calls, 2)
        self.assertEqual(later.discovered_at, first.discovered_at)
        self.assertNotEqual(later.listed_at, first.listed_at)

    async def test_each_change_triggers_rediscovery_and_drops_stale_probes(self) -> None:
        self.probe_outcomes = [tool_reply(True), tool_reply(True), tool_reply(False)]
        discovery = self.discovery()
        probed = await discovery.probe(ROUTE, "claude-a", KEY, key_fingerprint="fp-1")
        self.assertEqual((probed.native_tool_calls.value, probed.native_tool_calls.source), (True, "probed"))

        # A changed listing keeps probes for models that are still listed.
        self.lister.models.append(ListedModel(id="claude-b"))
        self.clock.advance(days=2)
        relisted = await discovery.discover(ROUTE, KEY, key_fingerprint="fp-1")
        self.assertEqual(relisted.facts_for("claude-a").native_tool_calls.value, True)
        self.assertEqual(len(relisted.models), 2)

        # A new key fingerprint forgets the probe.
        rekeyed = await discovery.discover(ROUTE, KEY, key_fingerprint="fp-2")
        self.assertEqual(rekeyed.facts_for("claude-a").native_tool_calls.source, "unknown")
        await discovery.probe(ROUTE, "claude-a", KEY, key_fingerprint="fp-2")

        # A new adapter version reruns the probe.
        upgraded = self.discovery(adapter_versions={"anthropic": "anthropic-messages/3"})
        facts = await upgraded.probe(ROUTE, "claude-a", KEY, key_fingerprint="fp-2")
        self.assertEqual(facts.native_tool_calls.value, False)
        self.assertEqual(len(self.probe_adapters), 3)
        self.assertTrue(all(adapter.closed for adapter in self.probe_adapters))

        calls = self.lister.calls
        await self.discovery(adapter_versions={"anthropic": "anthropic-messages/3"},
                             gta_version="0.5.0").discover(ROUTE, KEY, key_fingerprint="fp-2")
        self.assertEqual(self.lister.calls, calls + 1)

    async def test_maximum_age_forces_full_rediscovery(self) -> None:
        discovery = self.discovery(max_age=timedelta(days=7))
        first = await discovery.discover(ROUTE, KEY, key_fingerprint="fp-1")
        self.clock.advance(days=8)
        later = await discovery.discover(ROUTE, KEY, key_fingerprint="fp-1")
        self.assertNotEqual(later.discovered_at, first.discovered_at)
        self.assertIsNone(discovery.cached(ROUTE, key_fingerprint="other"))

    async def test_probe_runs_once_and_inconclusive_results_are_not_cached(self) -> None:
        from gta.completion import OutputLimitReachedError, Usage

        self.probe_outcomes = [
            OutputLimitReachedError(partial=None, usage=Usage(), provider_reason="length"),
            tool_reply(True),
        ]
        discovery = self.discovery()
        unknown = await discovery.probe(ROUTE, "claude-a", KEY, key_fingerprint="fp-1")
        self.assertEqual(unknown.native_tool_calls.source, "unknown")
        known = await discovery.probe(ROUTE, "claude-a", KEY, key_fingerprint="fp-1")
        again = await discovery.probe(ROUTE, "claude-a", KEY, key_fingerprint="fp-1")
        self.assertEqual(known, again)
        self.assertEqual(len(self.probe_adapters), 2)
        request = self.probe_adapters[-1].requests[0]
        self.assertEqual((request.tools, request.max_output_tokens), ((PROBE_TOOL,), 512))

    async def test_contradiction_and_observation_update_the_cache(self) -> None:
        self.probe_outcomes = [tool_reply(True), InvalidRequestError("tools unsupported")]
        self.lister.models = [ListedModel(id="qwen")]
        route = Route(id="kisski", provider="anthropic")
        discovery = self.discovery()
        await discovery.probe(route, "qwen", KEY, key_fingerprint="fp")
        discovery.observe_context_window(route, "qwen", 32_768)
        observed = discovery.cached(route, key_fingerprint="fp").facts_for("qwen")
        self.assertEqual((observed.context_window_tokens.value, observed.context_window_tokens.source),
                         (32_768, "observed"))

        discovery.invalidate(route, "qwen")
        calls = self.lister.calls
        relearned = await discovery.probe(route, "qwen", KEY, key_fingerprint="fp")
        self.assertEqual(self.lister.calls, calls + 1)
        self.assertEqual((relearned.native_tool_calls.value, relearned.native_tool_calls.source),
                         (False, "probed"))
        discovery.invalidate(route)
        self.assertIsNone(discovery.cached(route, key_fingerprint="fp"))

    async def test_damaged_cache_file_reads_as_absent(self) -> None:
        discovery = self.discovery()
        await discovery.discover(ROUTE, KEY, key_fingerprint="fp-1")
        discovery.cache.path_for(ROUTE).write_text("{not json", encoding="utf-8")
        await discovery.discover(ROUTE, KEY, key_fingerprint="fp-1")
        self.assertEqual(self.lister.calls, 2)

    async def test_listing_failure_updates_route_status(self) -> None:
        async def refused(provider: str, credentials: Credentials) -> Any:
            raise AuthenticationError("Provider authentication failed")

        discovery = self.discovery(lister=refused)
        with self.assertRaises(AuthenticationError):
            await discovery.discover(ROUTE, KEY, key_fingerprint="fp-1")
        self.assertEqual(discovery.status.latest(ROUTE.id).state, "invalid_key")


async def _items(items: list[Any]):
    for item in items:
        yield item


class ListingTests(unittest.IsolatedAsyncioTestCase):
    async def test_anthropic_reports_limits_and_thinking(self) -> None:
        listed = [NS(id="claude-a", display_name="Claude A", max_input_tokens=200_000, max_tokens=64_000,
                     capabilities=NS(thinking=NS(supported=True)))]
        client = NS(models=NS(list=lambda: _items(listed)), close=AsyncMock())
        listing = await list_models("anthropic", KEY, client_factory=lambda **_: client)
        model = listing.models[0]
        self.assertEqual((model.context_window_tokens, model.max_output_tokens, model.thinking),
                         (200_000, 64_000, True))
        client.close.assert_awaited_once()

    async def test_gemini_reports_limits_and_openai_identities_only(self) -> None:
        listed = [NS(name="models/gemini-x", display_name="Gemini X", input_token_limit=1_048_576,
                     output_token_limit=65_536, thinking=True)]
        aio = NS(models=NS(list=AsyncMock(return_value=_items(listed))), aclose=AsyncMock())
        gemini = await list_models("google", KEY, client_factory=lambda **_: NS(aio=aio, close=lambda: None))
        self.assertEqual(gemini.models[0].context_window_tokens, 1_048_576)
        openai_client = NS(models=NS(list=lambda: _items([NS(id="gpt-b"), NS(id="gpt-a")])), close=AsyncMock())
        openai = await list_models("openai", KEY, client_factory=lambda **_: openai_client)
        self.assertEqual([model.id for model in openai.models], ["gpt-a", "gpt-b"])
        self.assertIsNone(openai.models[0].context_window_tokens)
        reordered = listing_of(list(reversed(openai.models)))
        self.assertEqual(reordered.digest, openai.digest)


class RouteStatusTests(unittest.IsolatedAsyncioTestCase):
    async def test_service_records_route_outcomes_but_not_request_errors(self) -> None:
        board = RouteStatusBoard()
        request = CompletionRequest(provider="fixture", model="m", connection_mode="mock",
                                    messages=(Message(role="user", content="hi"),))
        outcomes = [RateLimitedError(retry_after=30), InvalidRequestError("bad input"),
                    CompletionResponse(message=Message(role="assistant", content="ok"))]
        service = CompletionService(MockAdapter(outcomes), policy=RetryPolicy(1, 5, 0, 0), status=board)
        with self.assertRaises(RateLimitedError):
            await service.complete(request, route_id="r1")
        self.assertEqual((board.latest("r1").state, board.latest("r1").retry_after_seconds),
                         ("rate_limited", 30))
        with self.assertRaises(InvalidRequestError):
            await service.complete(request, route_id="r1")
        self.assertEqual(board.latest("r1").state, "rate_limited")
        await service.complete(request, route_id="r1")
        self.assertEqual([status.state for status in board.snapshot()], ["ok"])


if __name__ == "__main__":
    unittest.main()
