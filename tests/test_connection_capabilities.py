"""Connection metadata cannot invent model-specific or live CLI support."""

from __future__ import annotations

import pytest

from gta.capabilities import ModelCapabilities
from gta.completion import connection_capabilities


@pytest.mark.parametrize("provider", ["openai", "google", "kisski", "anthropic"])
def test_api_support_does_not_claim_temperature_for_every_model(provider: str) -> None:
    facts = connection_capabilities(provider, "api")
    assert facts.supported is True
    assert facts.supports_temperature is None


def test_local_temperature_policy_and_unknown_transport_are_explicit() -> None:
    assert connection_capabilities("anthropic", "local").supports_temperature is False
    assert connection_capabilities("kisski", "local").supported is False
    unknown = connection_capabilities("custom", "local")
    assert unknown.supported is None and unknown.supports_temperature is None
    # A supported CLI name still says nothing about its installation or login.
    assert connection_capabilities("openai", "local").supports_temperature is False


def test_mock_connections_accept_fixture_provider_identities() -> None:
    facts = connection_capabilities("future-fixture-provider", "mock")
    assert facts.supported is True and facts.supports_temperature is None


def test_catalogue_display_label_preserves_raw_model_identity() -> None:
    caps = ModelCapabilities("models/future-model", "google", None, None, None, "unknown")
    assert caps.display_name == "future-model"
    assert caps.model_name == "models/future-model"


def test_canonical_output_cap_support_is_transport_owned():
    for provider in ("openai", "google", "kisski", "anthropic"):
        assert connection_capabilities(provider, "api").supports_max_output_tokens is True
    assert connection_capabilities("anthropic", "local").supports_max_output_tokens is True
    assert connection_capabilities("openai", "local").supports_max_output_tokens is False
    assert connection_capabilities("future", "local").supports_max_output_tokens is None
