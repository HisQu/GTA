"""
Unit tests for gta.capabilities.

Covers:
- Successful live Gemini metadata fetch (mocked).
- Gemini live-fetch failure → provider_static fallback.
- OpenAI always uses provider_static.
- Cache hit (no second fetch).
- Cache expiry (stale entry triggers a fresh fetch).
- refresh=True bypasses the cache.
- Unknown model → gta_fallback.
- list_model_capabilities returns all registered models.
- ModelCapabilities.is_expired helper.
- ModelCapabilities.warn_if_exceeds emits the correct warnings.
- AssistantAPIClient.get_model_capabilities / list_model_capabilities delegates.
"""

import sys
import unittest
import asyncio
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from gta.capabilities import (  # noqa: E402
    ModelCapabilities,
    _CapabilitiesCache,
    _build_from_static,
    _cache,
    _fetch_gemini_live,
    _STATIC_LIMITS,
    DEFAULT_TTL_SECONDS,
    _GTA_FALLBACK_CONTEXT_WINDOW,
    _GTA_FALLBACK_MAX_OUTPUT,
    get_model_capabilities,
    list_available_models,
    list_model_capabilities,
)
from gta.model_definitions import _GEMINI_MODELS_FULL, _OPENAI_MODELS_FULL  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_caps(
    model_name: str = "models/gemini-2.5-pro",
    source: str = "provider_live",
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    age_seconds: float = 0,
) -> ModelCapabilities:
    """Convenience factory for a ModelCapabilities instance."""
    fetched_at = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
    return ModelCapabilities(
        model_name=model_name,
        context_window_tokens=1_000_000,
        max_output_tokens=65_536,
        supports_tools=True,
        source=source,  # type: ignore[arg-type]
        fetched_at=fetched_at,
        ttl_seconds=ttl_seconds,
    )


def _make_gemini_model_info(
    input_token_limit: int = 1_048_576,
    output_token_limit: int = 65_536,
    supported_generation_methods: list[str] | None = None,
) -> MagicMock:
    """Return a MagicMock that looks like a Gemini Model API response object."""
    mock = MagicMock()
    mock.input_token_limit = input_token_limit
    mock.output_token_limit = output_token_limit
    mock.supported_generation_methods = supported_generation_methods or ["generateContent", "countTokens"]
    return mock


# ---------------------------------------------------------------------------
# Tests: ModelCapabilities helpers
# ---------------------------------------------------------------------------

class TestModelCapabilitiesHelpers(unittest.TestCase):

    def test_is_not_expired_fresh(self):
        caps = _make_caps(ttl_seconds=3600, age_seconds=100)
        self.assertFalse(caps.is_expired())

    def test_is_expired_stale(self):
        caps = _make_caps(ttl_seconds=60, age_seconds=61)
        self.assertTrue(caps.is_expired())

    def test_is_not_expired_exactly_at_boundary(self):
        caps = _make_caps(ttl_seconds=60, age_seconds=59)
        self.assertFalse(caps.is_expired())

    def test_warn_if_exceeds_no_warning_within_limit(self):
        caps = _make_caps()
        with self.assertLogs("gta.capabilities", level="WARNING") as cm:
            # Trigger at least one log so assertLogs doesn't complain,
            # then verify our specific message is NOT there.
            import logging
            logging.getLogger("gta.capabilities").warning("sentinel")
            caps.warn_if_exceeds(500_000, label="test")
        self.assertFalse(
            any("Token budget exceeded" in msg for msg in cm.output),
            "No warning expected when tokens are within limit.",
        )

    def test_warn_if_exceeds_emits_warning(self):
        caps = _make_caps()
        with self.assertLogs("gta.capabilities", level="WARNING") as cm:
            caps.warn_if_exceeds(1_100_000, label="system + history")
        self.assertTrue(
            any("Token budget exceeded" in msg for msg in cm.output),
            "Expected a budget-exceeded warning.",
        )
        # Check excess is mentioned
        self.assertTrue(any("100000 over limit" in msg for msg in cm.output))

    def test_warn_if_exceeds_unknown_limit(self):
        caps = ModelCapabilities(
            model_name="unknown-model",
            context_window_tokens=None,
            max_output_tokens=None,
            supports_tools=None,
            source="gta_fallback",
            fetched_at=datetime.now(timezone.utc),
            ttl_seconds=DEFAULT_TTL_SECONDS,
        )
        with self.assertLogs("gta.capabilities", level="WARNING") as cm:
            caps.warn_if_exceeds(100, label="test payload")
        self.assertTrue(any("unknown" in msg.lower() for msg in cm.output))


# ---------------------------------------------------------------------------
# Tests: _CapabilitiesCache
# ---------------------------------------------------------------------------

class TestCapabilitiesCache(unittest.TestCase):

    def setUp(self):
        self.cache = _CapabilitiesCache()

    def test_get_returns_none_when_empty(self):
        self.assertIsNone(self.cache.get("nonexistent"))

    def test_set_and_get_fresh_entry(self):
        caps = _make_caps(ttl_seconds=3600, age_seconds=0)
        self.cache.set("models/gemini-2.5-pro", caps)
        result = self.cache.get("models/gemini-2.5-pro")
        self.assertIs(result, caps)

    def test_get_returns_none_for_expired_entry(self):
        caps = _make_caps(ttl_seconds=1, age_seconds=5)  # already expired
        self.cache.set("models/gemini-2.5-flash", caps)
        self.assertIsNone(self.cache.get("models/gemini-2.5-flash"))

    def test_invalidate_single(self):
        caps = _make_caps()
        self.cache.set("gpt-4o", caps)
        self.cache.invalidate("gpt-4o")
        self.assertIsNone(self.cache.get("gpt-4o"))

    def test_invalidate_all(self):
        for name in ("gpt-4o", "gpt-5-mini", "models/gemini-2.5-flash"):
            self.cache.set(name, _make_caps(model_name=name))
        self.cache.invalidate()
        for name in ("gpt-4o", "gpt-5-mini", "models/gemini-2.5-flash"):
            self.assertIsNone(self.cache.get(name))


# ---------------------------------------------------------------------------
# Tests: _build_from_static
# ---------------------------------------------------------------------------

class TestBuildFromStatic(unittest.TestCase):

    def test_known_openai_model(self):
        caps = _build_from_static("gpt-4o", DEFAULT_TTL_SECONDS)
        self.assertEqual(caps.context_window_tokens, 128_000)
        self.assertEqual(caps.max_output_tokens, 16_384)
        self.assertTrue(caps.supports_tools)
        self.assertEqual(caps.source, "provider_static")

    def test_known_gemini_model(self):
        caps = _build_from_static("models/gemini-2.5-pro", DEFAULT_TTL_SECONDS)
        self.assertEqual(caps.context_window_tokens, 2_000_000)
        self.assertEqual(caps.source, "provider_static")

    def test_unknown_model_returns_gta_fallback(self):
        with self.assertLogs("gta.capabilities", level="WARNING"):
            caps = _build_from_static("models/nonexistent-model-xyz", DEFAULT_TTL_SECONDS)
        self.assertEqual(caps.source, "gta_fallback")
        self.assertEqual(caps.context_window_tokens, _GTA_FALLBACK_CONTEXT_WINDOW)
        self.assertEqual(caps.max_output_tokens, _GTA_FALLBACK_MAX_OUTPUT)

    def test_all_registered_models_have_static_entry(self):
        """Every model in the GTA registry must have a static-limits entry."""
        missing = []
        for full_name in list(_OPENAI_MODELS_FULL.values()) + list(_GEMINI_MODELS_FULL.values()):
            if full_name not in _STATIC_LIMITS:
                missing.append(full_name)
        self.assertEqual(
            missing, [],
            f"These models are in the registry but lack a _STATIC_LIMITS entry: {missing}",
        )


class TestListAvailableModels(unittest.IsolatedAsyncioTestCase):

    async def test_groups_registered_models_by_provider(self):
        available = await list_available_models()

        self.assertIn("openai", available)
        self.assertIn("google", available)
        self.assertIn("gpt-4o", available["openai"])
        self.assertIn("models/gemini-2.5-pro", available["google"])

    async def test_can_filter_provider(self):
        available = await list_available_models(provider="openai")

        self.assertEqual(set(available), {"openai"})
        self.assertIn("gpt-4o", available["openai"])


# ---------------------------------------------------------------------------
# Tests: _fetch_gemini_live
# ---------------------------------------------------------------------------

class TestFetchGeminiLive(unittest.IsolatedAsyncioTestCase):

    async def test_live_fetch_success(self):
        """Live fetch returns provider_live when the API call succeeds."""
        mock_info = _make_gemini_model_info(
            input_token_limit=2_097_152,
            output_token_limit=65_536,
        )

        mock_client = MagicMock()
        mock_client.aio.models.get = AsyncMock(return_value=mock_info)

        with patch("gta.capabilities.genai") as mock_genai_module:
            mock_genai_module.Client.return_value = mock_client
            caps = await _fetch_gemini_live(
                "models/gemini-2.5-pro", api_key="fake-key", ttl_seconds=DEFAULT_TTL_SECONDS
            )

        self.assertIsNotNone(caps)
        self.assertEqual(caps.source, "provider_live")
        self.assertEqual(caps.context_window_tokens, 2_097_152)
        self.assertEqual(caps.max_output_tokens, 65_536)
        self.assertTrue(caps.supports_tools)

    async def test_live_fetch_no_tool_support(self):
        """Model with no generateContent method → supports_tools=False."""
        mock_info = _make_gemini_model_info(
            supported_generation_methods=["predict"],
        )
        mock_client = MagicMock()
        mock_client.aio.models.get = AsyncMock(return_value=mock_info)

        with patch("gta.capabilities.genai") as mock_genai_module:
            mock_genai_module.Client.return_value = mock_client
            caps = await _fetch_gemini_live(
                "models/gemini-3-pro-image-preview",
                api_key="fake-key",
                ttl_seconds=DEFAULT_TTL_SECONDS,
            )

        self.assertIsNotNone(caps)
        self.assertFalse(caps.supports_tools)

    async def test_live_fetch_api_error_returns_none(self):
        """When the API raises, _fetch_gemini_live returns None (no exception propagated)."""
        mock_client = MagicMock()
        mock_client.aio.models.get = AsyncMock(side_effect=Exception("network timeout"))

        with patch("gta.capabilities.genai") as mock_genai_module:
            mock_genai_module.Client.return_value = mock_client
            with self.assertLogs("gta.capabilities", level="WARNING"):
                result = await _fetch_gemini_live(
                    "models/gemini-2.5-flash", api_key="fake-key", ttl_seconds=DEFAULT_TTL_SECONDS
                )

        self.assertIsNone(result)


# ---------------------------------------------------------------------------
# Tests: get_model_capabilities
# ---------------------------------------------------------------------------

class TestGetModelCapabilities(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        # Isolate each test by clearing the global cache.
        _cache.invalidate()

    async def test_gemini_live_success(self):
        """Gemini model → live fetch when API key is available and call succeeds."""
        mock_info = _make_gemini_model_info(input_token_limit=1_000_000)
        mock_client = MagicMock()
        mock_client.aio.models.get = AsyncMock(return_value=mock_info)

        with (
            patch("gta.capabilities.genai") as mock_genai_module,
            patch.dict("os.environ", {"GOOGLE_API_KEY": "fake-key"}),
        ):
            mock_genai_module.Client.return_value = mock_client
            caps = await get_model_capabilities("gemini-2.5-flash")

        self.assertEqual(caps.source, "provider_live")
        self.assertEqual(caps.context_window_tokens, 1_000_000)

    async def test_gemini_falls_back_to_static_on_api_error(self):
        """When the live API call fails, provider_static is used for Gemini."""
        mock_client = MagicMock()
        mock_client.aio.models.get = AsyncMock(side_effect=Exception("API down"))

        with (
            patch("gta.capabilities.genai") as mock_genai_module,
            patch.dict("os.environ", {"GOOGLE_API_KEY": "fake-key"}),
            self.assertLogs("gta.capabilities", level="WARNING"),
        ):
            mock_genai_module.Client.return_value = mock_client
            caps = await get_model_capabilities("gemini-2.5-pro")

        self.assertEqual(caps.source, "provider_static")

    async def test_gemini_falls_back_to_static_when_no_api_key(self):
        """When GOOGLE_API_KEY is absent, provider_static is used (no live call)."""
        env = {k: v for k, v in __import__("os").environ.items() if k != "GOOGLE_API_KEY"}
        with patch.dict("os.environ", env, clear=True):
            caps = await get_model_capabilities("gemini-2.5-flash")
        self.assertEqual(caps.source, "provider_static")

    async def test_openai_always_uses_static(self):
        """OpenAI models always return provider_static (no live endpoint)."""
        caps = await get_model_capabilities("gpt-4o")
        self.assertEqual(caps.source, "provider_static")
        self.assertEqual(caps.context_window_tokens, 128_000)

    async def test_short_alias_resolved(self):
        """Short aliases (e.g. 'gemini-2.5-flash') resolve correctly."""
        caps = await get_model_capabilities("gemini-2.5-flash")
        # The resolved name must match the full API name.
        self.assertEqual(caps.model_name, "models/gemini-2.5-flash")

    async def test_cache_hit_no_second_fetch(self):
        """Second call for the same model returns the cached entry."""
        mock_info = _make_gemini_model_info()
        mock_client = MagicMock()
        mock_client.aio.models.get = AsyncMock(return_value=mock_info)

        with (
            patch("gta.capabilities.genai") as mock_genai_module,
            patch.dict("os.environ", {"GOOGLE_API_KEY": "fake-key"}),
        ):
            mock_genai_module.Client.return_value = mock_client

            caps_first = await get_model_capabilities("gemini-2.5-flash")
            caps_second = await get_model_capabilities("gemini-2.5-flash")

        # Only one API call should have been made.
        self.assertEqual(mock_client.aio.models.get.call_count, 1)
        # Both calls return the same object.
        self.assertIs(caps_first, caps_second)

    async def test_refresh_bypasses_cache(self):
        """refresh=True forces a fresh fetch even when a valid cache entry exists."""
        mock_info = _make_gemini_model_info()
        mock_client = MagicMock()
        mock_client.aio.models.get = AsyncMock(return_value=mock_info)

        with (
            patch("gta.capabilities.genai") as mock_genai_module,
            patch.dict("os.environ", {"GOOGLE_API_KEY": "fake-key"}),
        ):
            mock_genai_module.Client.return_value = mock_client

            await get_model_capabilities("gemini-2.5-flash")            # First fetch
            await get_model_capabilities("gemini-2.5-flash", refresh=True)  # Must re-fetch

        self.assertEqual(mock_client.aio.models.get.call_count, 2)

    async def test_cache_expiry_triggers_fresh_fetch(self):
        """After TTL expires, the next call must bypass the stale cache."""
        # Seed the cache with an already-expired entry.
        stale = _make_caps(
            model_name="models/gemini-2.5-flash",
            source="provider_static",
            ttl_seconds=1,
            age_seconds=10,  # definitely expired
        )
        _cache.set("models/gemini-2.5-flash", stale)

        mock_info = _make_gemini_model_info(input_token_limit=999_999)
        mock_client = MagicMock()
        mock_client.aio.models.get = AsyncMock(return_value=mock_info)

        with (
            patch("gta.capabilities.genai") as mock_genai_module,
            patch.dict("os.environ", {"GOOGLE_API_KEY": "fake-key"}),
        ):
            mock_genai_module.Client.return_value = mock_client
            caps = await get_model_capabilities("gemini-2.5-flash")

        # A fresh live fetch must have occurred (stale entry discarded).
        self.assertEqual(mock_client.aio.models.get.call_count, 1)
        self.assertEqual(caps.context_window_tokens, 999_999)

    async def test_unknown_model_raises_value_error(self):
        """A completely unrecognised model name raises ValueError."""
        with self.assertRaises(ValueError):
            await get_model_capabilities("totally-unknown-model-xyz-12345")

    async def test_gemini_full_api_name_accepted(self):
        """Full 'models/…' names are accepted directly."""
        caps = await get_model_capabilities("models/gemini-2.5-pro")
        self.assertIsNotNone(caps)
        self.assertEqual(caps.model_name, "models/gemini-2.5-pro")


# ---------------------------------------------------------------------------
# Tests: list_model_capabilities
# ---------------------------------------------------------------------------

class TestListModelCapabilities(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        _cache.invalidate()

    async def test_returns_all_registered_models(self):
        """list_model_capabilities covers every model in the GTA registry."""
        # We do NOT need live API here; static is fine.
        env = {k: v for k, v in __import__("os").environ.items() if k != "GOOGLE_API_KEY"}
        with patch.dict("os.environ", env, clear=True):
            all_caps = await list_model_capabilities()

        expected_full_names = set(
            list(_OPENAI_MODELS_FULL.values()) + list(_GEMINI_MODELS_FULL.values())
        )
        returned_names = {c.model_name for c in all_caps}
        self.assertEqual(returned_names, expected_full_names)

    async def test_no_duplicates(self):
        """No model appears twice even when aliases point to the same full name."""
        env = {k: v for k, v in __import__("os").environ.items() if k != "GOOGLE_API_KEY"}
        with patch.dict("os.environ", env, clear=True):
            all_caps = await list_model_capabilities()
        names = [c.model_name for c in all_caps]
        self.assertEqual(len(names), len(set(names)))

    async def test_refresh_flag_propagated(self):
        """refresh=True on list_model_capabilities bypasses the cache for all models."""
        mock_info = _make_gemini_model_info()
        mock_client = MagicMock()
        mock_client.aio.models.get = AsyncMock(return_value=mock_info)

        gemini_count = len(set(_GEMINI_MODELS_FULL.values()))

        with (
            patch("gta.capabilities.genai") as mock_genai_module,
            patch.dict("os.environ", {"GOOGLE_API_KEY": "fake-key"}),
        ):
            mock_genai_module.Client.return_value = mock_client
            # First pass fills cache.
            await list_model_capabilities()
            first_call_count = mock_client.aio.models.get.call_count

            # Second pass with refresh=True should re-fetch all Gemini models.
            await list_model_capabilities(refresh=True)
            second_call_count = mock_client.aio.models.get.call_count

        # Each refresh must attempt a live call for every Gemini model.
        self.assertEqual(first_call_count, gemini_count)
        self.assertEqual(second_call_count, 2 * gemini_count)


# ---------------------------------------------------------------------------
# Tests: AssistantAPIClient integration
# ---------------------------------------------------------------------------

class TestAssistantAPIClientCapabilities(unittest.IsolatedAsyncioTestCase):
    """Integration test: AssistantAPIClient delegates correctly to capabilities.py."""

    def setUp(self):
        _cache.invalidate()

    async def test_get_model_capabilities_defaults_to_client_model(self):
        """When called without arguments, uses the client's own model."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fake-key"}):
            from gta.AssistantAPI.assistant_api import AssistantAPIClient
            client = AssistantAPIClient(model_name_for_creation="gpt-4o")
            caps = await client.get_model_capabilities()

        self.assertEqual(caps.model_name, "gpt-4o")
        self.assertEqual(caps.context_window_tokens, 128_000)

    async def test_get_model_capabilities_with_explicit_model(self):
        """When model_name is provided explicitly, it takes precedence."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fake-key"}):
            from gta.AssistantAPI.assistant_api import AssistantAPIClient
            client = AssistantAPIClient(model_name_for_creation="gpt-4o")
            caps = await client.get_model_capabilities("o3-mini")

        self.assertEqual(caps.model_name, "o3-mini")

    async def test_list_model_capabilities_returns_all(self):
        """list_model_capabilities returns entries for every registered model."""
        env = {k: v for k, v in __import__("os").environ.items() if k != "GOOGLE_API_KEY"}
        env["OPENAI_API_KEY"] = "fake-key"
        with patch.dict("os.environ", env, clear=True):
            from gta.AssistantAPI.assistant_api import AssistantAPIClient
            client = AssistantAPIClient(model_name_for_creation="gpt-4o")
            all_caps = await client.list_model_capabilities()

        expected_count = len(set(
            list(_OPENAI_MODELS_FULL.values()) + list(_GEMINI_MODELS_FULL.values())
        ))
        self.assertEqual(len(all_caps), expected_count)


# ---------------------------------------------------------------------------
# Regression: gemini-2.5-pro and gemini-2.5-flash return ≥1M context window
# ---------------------------------------------------------------------------

class TestGeminiContextWindowRegression(unittest.IsolatedAsyncioTestCase):
    """Acceptance criteria: gemini-2.5-pro and gemini-2.5-flash report ≥1M tokens."""

    def setUp(self):
        _cache.invalidate()

    async def _get_static(self, model_name: str) -> ModelCapabilities:
        env = {k: v for k, v in __import__("os").environ.items() if k != "GOOGLE_API_KEY"}
        with patch.dict("os.environ", env, clear=True):
            return await get_model_capabilities(model_name)

    async def test_gemini_2_5_flash_context_window(self):
        caps = await self._get_static("gemini-2.5-flash")
        self.assertGreaterEqual(
            caps.context_window_tokens, 1_000_000,
            f"gemini-2.5-flash context window ({caps.context_window_tokens}) is below 1M.",
        )

    async def test_gemini_2_5_pro_context_window(self):
        caps = await self._get_static("gemini-2.5-pro")
        self.assertGreaterEqual(
            caps.context_window_tokens, 1_000_000,
            f"gemini-2.5-pro context window ({caps.context_window_tokens}) is below 1M.",
        )

    async def test_all_gemini_models_have_positive_limits(self):
        env = {k: v for k, v in __import__("os").environ.items() if k != "GOOGLE_API_KEY"}
        with patch.dict("os.environ", env, clear=True):
            for full_name in _GEMINI_MODELS_FULL.values():
                caps = await get_model_capabilities(full_name)
                self.assertIsNotNone(caps.context_window_tokens, f"{full_name} has no context window.")
                self.assertGreater(caps.context_window_tokens, 0, f"{full_name} context window is 0.")


if __name__ == "__main__":
    unittest.main()
