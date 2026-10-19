"""Runtime facts are optional observations, never reconstructed provider history."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from gta.completion import (
    CompletionRequest,
    CompletionResponse,
    CompletionRuntimeFacts,
    Credentials,
    Message,
    response_from_dict,
    runtime,
)
from gta.completion.providers import OpenAIAdapter
from tests.support.provider_streams import openai_create


def _distribution(raw=None):
    return SimpleNamespace(version="0.4.0a1", read_text=lambda _path: raw)


def test_absent_and_observed_response_facts_roundtrip_without_backfilling():
    old = CompletionResponse(message=Message(role="assistant", content="Recorded text")).to_dict()
    assert "runtime_facts" not in old
    assert response_from_dict(old).to_dict() == old
    facts = CompletionRuntimeFacts(adapter_id="gta.adapter", gta_version="0.4.0a1",
        gta_revision="a" * 40, sdk_name="openai", sdk_version="2.15.0")
    observed = CompletionResponse(message=Message(role="assistant", content="New text"), runtime_facts=facts)
    assert response_from_dict(observed.to_dict()) == observed
    assert "cli_version" not in observed.to_dict()["runtime_facts"]
    with pytest.raises(ValidationError):
        facts.sdk_version = "new version"
    with pytest.raises(ValidationError):
        CompletionRuntimeFacts(adapter_id="gta.adapter", sdk_version="2.15.0")
    with pytest.raises(ValidationError):
        CompletionRuntimeFacts(adapter_id="gta.adapter", cli_version="0.159.2")
    with pytest.raises(ValidationError):
        CompletionRuntimeFacts(adapter_id="gta.adapter", profile_path="private")


@pytest.mark.parametrize("raw, revision", [
    (None, None),
    ('{"dir_info":{"editable":true}}', None),
    (json.dumps({"dir_info": {"editable": True}, "vcs_info": {"commit_id": "a" * 40}}), None),
    ('{"url":"private"}', None),
    ('{"vcs_info":{"commit_id":"branch-name"}}', None),
    ('{"vcs_info":"unexpected"}', None),
    ('not JSON', None),
    (json.dumps({"url": "https://private:secret@example.invalid", "vcs_info": {"commit_id": "a" * 40}}), "a" * 40),
    (json.dumps({"vcs_info": {"commit_id": "b" * 64}}), "b" * 64),
])
def test_only_observed_immutable_revision_is_retained(monkeypatch, raw, revision):
    monkeypatch.setattr(runtime.importlib.metadata, "distribution", lambda _name: _distribution(raw))
    facts = runtime.completion_runtime_facts(OpenAIAdapter())
    assert facts.gta_revision == revision
    assert facts.gta_version == "0.4.0a1"
    assert facts.sdk_name is facts.sdk_version is None
    assert "url" not in facts.model_dump_json() and "secret" not in facts.model_dump_json()


def test_missing_distribution_metadata_stays_unknown(monkeypatch):
    def absent(name):
        raise runtime.importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(runtime.importlib.metadata, "distribution", absent)
    facts = runtime.completion_runtime_facts(OpenAIAdapter(), sdk_name="openai")
    assert facts.gta_version is facts.gta_revision is facts.sdk_version is None
    assert facts.sdk_name == "openai"


@pytest.mark.asyncio
async def test_default_sdk_identity_is_observed_but_injected_client_does_not_claim_it(monkeypatch):
    import openai
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText
    monkeypatch.setattr(runtime.importlib.metadata, "distribution", lambda _name: _distribution())
    monkeypatch.setattr(runtime.importlib.metadata, "version", lambda name: "2.15.0" if name == "openai" else None)
    raw = SimpleNamespace(output=[ResponseOutputMessage(id="msg-1", type="message", role="assistant",
        status="completed", content=[ResponseOutputText(type="output_text", text="Reply", annotations=[])])],
        usage=None, model="actually-served", _request_id="actual-request",
                          status="completed", incomplete_details=None)
    client = SimpleNamespace(responses=SimpleNamespace(create=openai_create(raw)), close=AsyncMock())
    def constructor(**_kwargs):
        return client
    monkeypatch.setattr(openai, "AsyncOpenAI", constructor)
    request = CompletionRequest(provider="openai", model="requested", messages=(Message(role="user", content="Fixture"),))
    default = await OpenAIAdapter().complete(request, Credentials(api_key="fixture-only"))
    injected = await OpenAIAdapter(client_factory=constructor).complete(request, Credentials(api_key="fixture-only"))
    assert default.runtime_facts.sdk_name == "openai" and default.runtime_facts.sdk_version == "2.15.0"
    assert injected.runtime_facts.sdk_name is injected.runtime_facts.sdk_version is None
    assert default.provider_model == injected.provider_model == "actually-served"
    assert default.request_id == injected.request_id == "actual-request"
    assert client.responses.create.await_count == client.close.await_count == 2
