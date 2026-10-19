"""Retained Responses use exact scoped prefixes, never retry uncertain inference."""

import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from openai.types.responses import ResponseOutputMessage, ResponseOutputText
from pydantic import ValidationError

from gta.completion import (
    CompletionRequest,
    CompletionService,
    Credentials,
    Message,
    RetainedSessionContext,
    RetryPolicy,
    connection_capabilities,
    request_from_dict,
    response_from_dict,
)
from gta.completion.errors import (
    AuthenticationError,
    ProviderCleanupError,
    ProviderRequestTimeoutError,
    UnavailableError,
)
from gta.completion.providers import OpenAIAdapter
from gta.completion.tools import render_emulated_request
from tests.support.provider_streams import FakeStream, openai_events


def request():
    return CompletionRequest(provider="openai", model="exact-model", max_output_tokens=32,
        messages=(Message(role="system", content="Authored guidance"), Message(role="user", content="Question")),
        session_context=RetainedSessionContext(connection_id="owner-connection", scope="stage-one"))


class SDKError(Exception):
    def __init__(self, status):
        self.status_code = status


class Responses:
    def __init__(self):
        self.calls = []
        self.records = {}
        self.retrieve = AsyncMock(side_effect=self._retrieve)
        self.create = AsyncMock(side_effect=self._create)

    async def _retrieve(self, identity):
        return self.records[identity]

    async def _create(self, **params):
        self.calls.append(params)
        identity = f"response-{len(self.calls)}"
        raw = NS(id=identity, store=params["store"], status="completed", model="actual-model",
            output=[ResponseOutputMessage(id=f"message-{identity}", type="message", role="assistant",
                status="completed", content=[ResponseOutputText(type="output_text", text="Answer", annotations=[])])],
            usage=NS(input_tokens=70, output_tokens=4, input_tokens_details=NS(cached_tokens=12)))
        self.records[identity] = raw
        assert params["stream"] is True
        return FakeStream(openai_events(raw))


def adapter(responses, *, fail_close=False):
    clients = []
    def factory(**_kwargs):
        client = NS(responses=responses, close=AsyncMock(side_effect=OSError() if fail_close else None))
        clients.append(client)
        return client
    return OpenAIAdapter(native_tools=True, client_factory=factory), clients


def next_request(first, result):
    return first.model_copy(update={"messages": (*first.messages, result.message, Message(role="user", content="Correction")),
                                    "session": result.session})


@pytest.mark.asyncio
async def test_retained_delta_preserves_full_roles_native_output_and_actual_usage():
    sdk = Responses()
    owner, clients = adapter(sdk)
    first = request()
    result = await owner.complete(first, Credentials(api_key="synthetic-only"))
    second = next_request(first, response_from_dict(result.to_dict()))
    # Equivalent newly constructed credentials keep the same connection lifetime.
    followup = await owner.complete(request_from_dict(second.to_dict()), Credentials(api_key="synthetic-only"))
    assert sdk.calls[0]["store"] is True and sdk.calls[1]["previous_response_id"] == result.session.data["response_id"]
    assert sdk.calls[1]["input"] == [{"role": "user", "content": "Correction"}]
    native_output = result.message.provider_state.data["output"]
    reconstructed = sdk.calls[0]["input"] + native_output + sdk.calls[1]["input"]
    assert reconstructed == [{"role": "developer", "content": "Authored guidance"},
        {"role": "user", "content": "Question"}, *native_output, {"role": "user", "content": "Correction"}]
    assert len(json.dumps(sdk.calls[1]["input"])) < len(json.dumps(reconstructed))
    assert followup.usage.input_tokens == 70 and followup.usage.cached_input_tokens == 12
    assert followup.provider_model == "actual-model" and followup.session is not None
    assert "synthetic-only" not in json.dumps(followup.to_dict())
    assert sdk.retrieve.await_count == 1 and all(client.close.await_count == 1 for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["prefix", "native_output", "connection", "scope", "temperature", "cap", "credential", "issuer", "tamper"])
async def test_changed_authority_or_prefix_replays_all_native_context_before_one_create(change):
    sdk = Responses()
    owner, _ = adapter(sdk)
    first = request()
    credentials = Credentials(api_key="synthetic-only")
    result = await owner.complete(first, credentials)
    second = next_request(first, result)
    if change == "prefix":
        second = second.model_copy(update={"messages": (Message(role="system", content="Changed guidance"), *second.messages[1:])})
    elif change == "native_output":
        state = result.message.provider_state.model_copy(update={"data": {"output": [{"type": "message", "role": "assistant", "content": "Changed"}]}})
        second = second.model_copy(update={"messages": (*first.messages, result.message.model_copy(update={"provider_state": state}), second.messages[-1])})
    elif change in ("connection", "scope"):
        field = "connection_id" if change == "connection" else "scope"
        second = second.model_copy(update={"session_context": first.session_context.model_copy(update={field: "different"})})
    elif change == "temperature":
        second = second.model_copy(update={"temperature": .3})
    elif change == "cap":
        second = second.model_copy(update={"max_output_tokens": 64})
    elif change == "credential":
        credentials = Credentials(api_key="different-synthetic-key")
    elif change == "issuer":
        owner, _ = adapter(sdk)
    else:
        second = second.model_copy(update={"session": result.session.model_copy(update={"data": dict(result.session.data) | {"response_id": "unowned-response"}})})
    await owner.complete(second, credentials)
    assert sdk.create.await_count == 2 and sdk.retrieve.await_count == 0
    assert "previous_response_id" not in sdk.calls[1]
    assert sdk.calls[1]["input"][0]["role"] == "developer"
    assert sdk.calls[1]["input"][-1] == {"role": "user", "content": "Correction"}
    assert len(sdk.calls[1]["input"]) == 4


@pytest.mark.asyncio
async def test_known_missing_preflight_replays_once_with_exact_native_output():
    sdk = Responses()
    owner, _ = adapter(sdk)
    first = request()
    credentials = Credentials(api_key="synthetic-only")
    result = await owner.complete(first, credentials)
    sdk.retrieve.side_effect = SDKError(404)
    await owner.complete(next_request(first, result), credentials)
    assert sdk.retrieve.await_count == 1 and sdk.create.await_count == 2
    assert "previous_response_id" not in sdk.calls[1]
    assert sdk.calls[1]["input"][2] == result.message.provider_state.data["output"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("status,expected", [(401, AuthenticationError), (500, UnavailableError)])
async def test_preflight_failure_does_not_dispatch_new_inference(status, expected):
    sdk = Responses()
    owner, _ = adapter(sdk)
    credentials = Credentials(api_key="synthetic-only")
    first = request()
    result = await owner.complete(first, credentials)
    sdk.retrieve.side_effect = SDKError(status)
    with pytest.raises(expected) as failure:
        await owner.complete(next_request(first, result), credentials)
    assert failure.value.code in {"authentication", "unavailable"}
    assert sdk.create.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["server", "timeout", "canonical_server", "canonical_timeout", "cleanup", "cancel"])
async def test_uncertain_submission_has_one_create_under_service_retry_policy(failure):
    sdk = Responses()
    owner, _ = adapter(sdk, fail_close=failure == "cleanup")
    if failure != "cleanup":
        sdk.create.side_effect = {"server": SDKError(503), "timeout": TimeoutError(),
            "canonical_server": UnavailableError("synthetic uncertainty"),
            "canonical_timeout": ProviderRequestTimeoutError(provider="openai", model="exact-model", timeout_seconds=1),
            "cancel": asyncio.CancelledError()}[failure]
    expected = asyncio.CancelledError if failure == "cancel" else ProviderCleanupError
    async with CompletionService(owner, policy=RetryPolicy(max_attempts=3)) as service:
        with pytest.raises(expected):
            await service.complete(request(), Credentials(api_key="synthetic-only"))
    assert sdk.create.await_count == 1


@pytest.mark.asyncio
async def test_stateless_wire_unchanged_and_unretained_response_never_issues_cursor():
    sdk = Responses()
    owner, _ = adapter(sdk)
    plain = request().model_copy(update={"session_context": None})
    assert "session_context" not in plain.to_dict()
    result = await owner.complete(plain, Credentials(api_key="synthetic-only"))
    assert sdk.calls[0]["store"] is False and result.session is None
    original = sdk._create
    async def unretained(**params):
        stream = await original(**params)
        sdk.records[f"response-{len(sdk.calls)}"].store = False
        return stream
    sdk.create.side_effect = unretained
    result = await owner.complete(request(), Credentials(api_key="synthetic-only"))
    assert sdk.calls[1]["store"] is True and result.session is None


def test_canonical_capability_and_emulation_clear_retention_context():
    assert connection_capabilities("openai", "api").supports_retained_sessions
    assert not connection_capabilities("openai", "local").supports_retained_sessions
    with pytest.raises(ValidationError):
        CompletionRequest.model_validate(request().model_dump() | {"provider": "google"})
    assert render_emulated_request(request()).session_context is None
