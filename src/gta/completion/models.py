"""Provider-neutral completion values and versioned JSON wire contract.

Models are frozen at the attribute level. JSON object contents are copied during
validation, but nested dictionaries remain mutable; callers should pass
serialized copies across trust boundaries.
"""

from __future__ import annotations

import json
import math
from typing import Annotated, Any, Literal, cast

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

ConnectionMode = Literal["api", "local", "mock"]
ToolMode = Literal["native", "emulated"]
Role = Literal["system", "developer", "user", "assistant", "tool"]


class ContractModel(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _json_object(value: Any) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")

    def check_keys(item: Any) -> None:
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise ValueError("JSON object keys must be strings")
            for nested in item.values():
                check_keys(nested)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                check_keys(nested)

    check_keys(value)
    try:
        return cast(
            dict[str, JsonValue], json.loads(json.dumps(value, allow_nan=False))
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Expected a finite JSON object") from error


def _wire_version(value: Any) -> int:
    if type(value) is not int or value != 1:
        raise ValueError("Unsupported completion schema version")
    return value


JsonObject = Annotated[dict[str, JsonValue], BeforeValidator(_json_object)]
WireVersion = Annotated[Literal[1], BeforeValidator(_wire_version)]


class ToolCall(ContractModel):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: JsonObject = Field(default_factory=dict)


class ToolDefinition(ContractModel):
    """A tool the model may call; ``parameters`` is its JSON Schema.

    ``strict`` asks the provider to enforce the schema exactly when it generates
    arguments. Strict schemas must list every property as required and set
    ``additionalProperties: false`` on every object.

    - OpenAI Responses sends ``strict`` as given, and ``false`` when it is ``None``.
      Omitted, the API turns schemas into strict ones where it can, and the model
      must then fill every optional argument.
    - KISSKI (Chat Completions) sends it inside the function object only when it
      is set; omitted, that API is non-strict.
    - Anthropic, Gemini and emulated tools ignore it.
    """

    name: str = Field(min_length=1)
    description: str
    parameters: JsonObject
    strict: bool | None = None


class SessionState(ContractModel):
    """Versioned provider state, bound to one provider/model/mode identity.

    On a Message, this preserves native response fragments needed for replay.
    CompletionRequest.session instead carries an optional resume cursor.
    """

    version: int = Field(ge=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    connection_mode: ConnectionMode
    data: JsonObject


class Message(ContractModel):
    role: Role
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    provider_state: SessionState | None = None

    @model_validator(mode="after")
    def valid_message(self) -> Message:
        if self.tool_calls and self.role != "assistant":
            raise ValueError("Only assistant messages can contain tool calls")
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("Tool messages require tool_call_id")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ValueError("Only tool messages can set tool_call_id")
        if self.provider_state is not None and self.role != "assistant":
            raise ValueError("Only assistant messages can contain provider state")
        if self.content is None and not self.tool_calls and self.provider_state is None:
            raise ValueError("A message needs content, tool calls or provider state")
        return self


class Usage(ContractModel):
    """Provider-reported token counts; None means the provider did not report it.

    ``input_tokens`` counts every input token, including tokens read from or
    written to a prompt cache. ``output_tokens`` includes reasoning tokens.
    """

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    cache_write_input_tokens: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None,
    )
    reasoning_tokens: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None,
    )


class OutputBudgetPolicy(ContractModel):
    """Measured inputs for fitting the output cap into the model's context window.

    ``prompt_tokens`` must be a measurement (a provider token count or the
    caller's tokenizer), never an estimate. A None value gives no window cap.
    """

    context_window_tokens: int | None = Field(default=None, ge=1)
    prompt_tokens: int | None = Field(default=None, ge=0)
    safety_margin_tokens: int = Field(default=1024, ge=0)


class OutputBudget(ContractModel):
    """How the output cap of one request was set, for the caller's records."""

    effective_cap: int | None = Field(ge=1)
    configured_cap: int | None = Field(ge=1)
    context_window_tokens: int | None = Field(ge=1)
    prompt_tokens: int | None = Field(ge=0)
    safety_margin_tokens: int = Field(ge=0)
    source: Literal["configured", "context_window", "provider_overflow", "none"]


class RetainedSessionContext(ContractModel):
    """Explicit provider retention for one caller-owned connection and stage."""

    retention: Literal["provider"] = "provider"
    connection_id: str = Field(min_length=1, max_length=120)
    scope: str = Field(min_length=1, max_length=160)


class CompletionRequest(ContractModel):
    schema_version: WireVersion = 1

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    messages: tuple[Message, ...] = Field(min_length=1)
    connection_mode: ConnectionMode = "api"
    tools: tuple[ToolDefinition, ...] = ()
    tool_mode: ToolMode = "native"
    session: SessionState | None = None
    session_context: RetainedSessionContext | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    max_output_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = None
    # An opaque caller-chosen key for requests that share a prompt prefix, sent to
    # providers that route or account prompt caches by key (OpenAI).
    prompt_cache_key: str | None = Field(
        default=None, min_length=1, max_length=256,
        exclude_if=lambda value: value is None,
    )
    # When set, the service caps output at what fits the window (gta.completion.budget).
    output_budget: OutputBudgetPolicy | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )

    @field_validator("temperature")
    @classmethod
    def valid_temperature(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("temperature must be finite")
        return value

    @model_validator(mode="after")
    def valid_session(self) -> CompletionRequest:
        if self.session_context is not None:
            from .capabilities import connection_capabilities

            if not connection_capabilities(self.provider, self.connection_mode).supports_retained_sessions:
                raise ValueError("Connection does not support retained provider sessions")
        if self.session is not None and (
            self.session.provider,
            self.session.model,
            self.session.connection_mode,
        ) != (self.provider, self.model, self.connection_mode):
            raise ValueError(
                "Session identity must match request provider, model and mode"
            )
        for message in self.messages:
            if message.provider_state is not None and (
                message.provider_state.provider,
                message.provider_state.model,
                message.provider_state.connection_mode,
            ) != (self.provider, self.model, self.connection_mode):
                raise ValueError("Message provider state identity must match request")
        return self


class CompletionRuntimeFacts(ContractModel):
    """Non-secret facts observed by the adapter that performed this completion.

    Package versions come from installed distribution metadata. CLI versions
    reuse the completion's existing version check; none is inferred from a
    requested model, configured executable, catalogue or earlier heartbeat.
    """

    adapter_id: str = Field(min_length=1, max_length=200)
    gta_version: str | None = Field(default=None, min_length=1, max_length=160,
                                    exclude_if=lambda value: value is None)
    gta_revision: str | None = Field(default=None, pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$",
                                     exclude_if=lambda value: value is None)
    sdk_name: str | None = Field(default=None, min_length=1, max_length=160,
                                 exclude_if=lambda value: value is None)
    sdk_version: str | None = Field(default=None, min_length=1, max_length=160,
                                    exclude_if=lambda value: value is None)
    cli_name: str | None = Field(default=None, min_length=1, max_length=160,
                                 exclude_if=lambda value: value is None)
    cli_version: str | None = Field(default=None, min_length=1, max_length=160,
                                    exclude_if=lambda value: value is None)

    @field_validator("adapter_id", "gta_version", "sdk_name", "sdk_version", "cli_name", "cli_version")
    @classmethod
    def trimmed_facts(cls, value: str | None) -> str | None:
        if value is not None and value != value.strip():
            raise ValueError("Runtime facts must be nonempty trimmed values")
        return value

    @model_validator(mode="after")
    def named_versions(self) -> CompletionRuntimeFacts:
        if self.sdk_version is not None and self.sdk_name is None:
            raise ValueError("An observed SDK version requires its package name")
        if self.cli_version is not None and self.cli_name is None:
            raise ValueError("An observed CLI version requires its CLI name")
        return self


class SamplingSettings(ContractModel):
    """Sampling values an adapter actually sent, so a caller can record and repeat them."""

    temperature: float | None = Field(default=None, exclude_if=lambda value: value is None)
    top_p: float | None = Field(default=None, exclude_if=lambda value: value is None)
    source: Literal["request", "model_default"]


class CompletionResponse(ContractModel):
    schema_version: WireVersion = 1

    message: Message
    usage: Usage = Field(default_factory=Usage)
    session: SessionState | None = None
    finish_reason: str | None = None
    provider_model: str | None = None
    request_id: str | None = None
    runtime_facts: CompletionRuntimeFacts | None = Field(default=None, exclude_if=lambda value: value is None)
    sampling: SamplingSettings | None = Field(default=None, exclude_if=lambda value: value is None)
    # The cap the service applied when it budgeted or refitted the request.
    output_budget: OutputBudget | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def valid_response(self) -> CompletionResponse:
        if self.message.role != "assistant":
            raise ValueError("Completion response requires an assistant message")
        return self


class TokenEstimate(ContractModel):
    tokens: int = Field(ge=0)
    is_estimate: Literal[True] = True


def estimate_tokens(messages: tuple[Message, ...] | list[Message]) -> TokenEstimate:
    """A rough budgeting hint, never provider-reported usage."""
    characters = sum(len(message.model_dump_json()) for message in messages)
    return TokenEstimate(tokens=max(1, (characters + 3) // 4))


def request_from_dict(data: dict[str, Any]) -> CompletionRequest:
    return CompletionRequest.model_validate_json(json.dumps(data, allow_nan=False))


def response_from_dict(data: dict[str, Any]) -> CompletionResponse:
    return CompletionResponse.model_validate_json(json.dumps(data, allow_nan=False))
