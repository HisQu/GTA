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
    name: str = Field(min_length=1)
    description: str
    parameters: JsonObject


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
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)


class CompletionRequest(ContractModel):
    schema_version: WireVersion = 1

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    messages: tuple[Message, ...] = Field(min_length=1)
    connection_mode: ConnectionMode = "api"
    tools: tuple[ToolDefinition, ...] = ()
    tool_mode: ToolMode = "native"
    session: SessionState | None = None
    max_output_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = None

    @field_validator("temperature")
    @classmethod
    def valid_temperature(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("temperature must be finite")
        return value

    @model_validator(mode="after")
    def valid_session(self) -> CompletionRequest:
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


class CompletionResponse(ContractModel):
    schema_version: WireVersion = 1

    message: Message
    usage: Usage = Field(default_factory=Usage)
    session: SessionState | None = None
    finish_reason: str | None = None
    provider_model: str | None = None
    request_id: str | None = None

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
