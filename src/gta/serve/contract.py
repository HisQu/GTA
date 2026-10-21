"""The versioned stdio contract: every method's params and result, and its events.

Callers that are not Python (DMW's TypeScript connector) generate their types from
the JSON Schema that ``gta schema export`` writes from these models. Change
``CONTRACT_VERSION`` with every contract change: the major part on a breaking
change, the minor part on an addition.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, JsonValue

from gta.completion.discovery import ModelFacts, RouteCapabilities, RouteStatus
from gta.completion.events import CompletionEvent
from gta.completion.models import (
    CompletionRequest,
    CompletionResponse,
    ContractModel,
    Message,
    OutputBudget,
    Usage,
)

CONTRACT_VERSION = "1.2.0"
JSONRPC_VERSION = "2.0"


class CallCredentials(ContractModel):
    """A key the caller read from the OS keychain; held in memory only, never logged."""

    api_key: str = Field(min_length=1, repr=False)
    base_url: str | None = Field(default=None, min_length=1)


class RouteConfig(ContractModel):
    id: str = Field(min_length=1, max_length=120)
    provider: Literal["openai", "anthropic", "google", "kisski"]
    base_url: str | None = Field(default=None, min_length=1)
    credentials: CallCredentials | None = None
    # A caller-made fingerprint of the key, for the capability cache; never the key.
    key_fingerprint: str | None = Field(default=None, min_length=1, max_length=200)
    # Send tools natively even before a probe confirms it, on the caller's own evidence.
    native_tools: bool = False


class ClientInfo(ContractModel):
    name: str = Field(min_length=1, max_length=120)
    version: str | None = Field(default=None, max_length=120)


class InitializeParams(ContractModel):
    contract_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    client: ClientInfo | None = None
    routes: tuple[RouteConfig, ...] = ()


class ProviderInfo(ContractModel):
    id: str
    adapter_version: str


class ReservedNamespace(ContractModel):
    """Methods planned under a namespace; calling one now returns method-not-found."""

    namespace: str
    planned_methods: tuple[str, ...]
    purpose: str


class InitializeResult(ContractModel):
    gta_version: str | None
    gta_revision: str | None = None
    contract_version: str
    providers: tuple[ProviderInfo, ...]
    routes: tuple[str, ...]
    reserved: tuple[ReservedNamespace, ...]


class RoutesStatusParams(ContractModel):
    route_ids: tuple[str, ...] | None = None


class RouteStatusEntry(ContractModel):
    route_id: str
    # None until a call, discovery or probe has shown the route's state.
    status: RouteStatus | None


class RoutesStatusResult(ContractModel):
    routes: tuple[RouteStatusEntry, ...]


class DiscoverParams(ContractModel):
    route_id: str
    force: bool = False
    credentials: CallCredentials | None = None


class ProbeParams(ContractModel):
    route_id: str
    model: str = Field(min_length=1)
    force: bool = False
    credentials: CallCredentials | None = None


class CompletionStreamParams(ContractModel):
    route_id: str
    request: CompletionRequest
    deadline_seconds: float | None = Field(default=None, gt=0)
    credentials: CallCredentials | None = None


class CompletionEventParams(ContractModel):
    """The ``completion.event`` notification for one ``completion.stream`` request."""

    request_id: str | int
    event: CompletionEvent


class CompletionStreamResult(ContractModel):
    response: CompletionResponse


class McpServer(ContractModel):
    """Where ``completion.tool_loop`` finds its tools: an MCP server over Streamable HTTP."""

    url: str = Field(pattern=r"^https?://\S+$")
    # The caller's bearer token for this MCP server; held in memory only, never logged.
    token: str = Field(min_length=1, repr=False)


class ToolLoopParams(ContractModel):
    route_id: str
    # The messages so far; ``tools`` and ``tool_mode`` are set by the loop.
    request: CompletionRequest
    mcp: McpServer
    # The MCP tools the model may use; others the server lists are not offered.
    allowed_tools: tuple[str, ...] = ()
    # Rounds of tool calls before the loop stops; the model is called at most one more time.
    maximum_tool_rounds: int = Field(ge=1, le=200)
    # Each model call's deadline, as for ``completion.stream``.
    deadline_seconds: float | None = Field(default=None, gt=0)
    credentials: CallCredentials | None = None


ToolLoopStopReason = Literal["end_turn", "max_tokens", "max_tool_rounds"]


class ToolLoopResult(ContractModel):
    # The new messages, in order: assistant messages and one tool message per call.
    messages: tuple[Message, ...]
    stop_reason: ToolLoopStopReason
    # The provider's usage of every model call, in order.
    usage: tuple[Usage, ...]


class ToolResultParams(ContractModel):
    """The ``completion.tool_result`` notification: a tool call of the loop finished."""

    request_id: str | int
    tool_call_id: str
    name: str
    is_error: bool


class CompletionCancelParams(ContractModel):
    request_id: str | int


class CompletionCancelResult(ContractModel):
    cancelled: bool


class EmptyParams(ContractModel):
    pass


class ErrorData(ContractModel):
    """``error.data`` for GTA failures: a stable code and only non-secret facts."""

    gta_code: str
    retry_after_seconds: float | None = None
    context_window_tokens: int | None = None
    prompt_tokens: int | None = None
    provider_reason: str | None = None
    partial: CompletionResponse | None = None
    usage: Usage | None = None
    output_budget: OutputBudget | None = None
    # ``completion.tool_loop``: the usage of the model calls that ran before the failure.
    loop_usage: tuple[Usage, ...] | None = None
    detail: JsonValue = None


RESERVED_NAMESPACES = (
    ReservedNamespace(
        namespace="session",
        planned_methods=("session.new", "session.prompt", "session.update", "session.request_permission",
                         "session.cancel", "session.close"),
        purpose=("Local agent sessions through ACP (the official agent-client-protocol Python SDK): "
                 "prompts with streamed updates, permission requests answered by a caller-supplied "
                 "policy, cancel and close. Planned after DMW MVP 2."),
    ),
    ReservedNamespace(
        namespace="batch",
        planned_methods=("batch.submit", "batch.status", "batch.results", "batch.cancel"),
        purpose="Bulk completions, for example a Workflow that issues many model steps.",
    ),
)

# Method name -> (params model, result model). ``completion.event`` is a notification.
METHODS: dict[str, tuple[type[ContractModel], type[ContractModel] | None]] = {
    "initialize": (InitializeParams, InitializeResult),
    "routes.status": (RoutesStatusParams, RoutesStatusResult),
    "capabilities.discover": (DiscoverParams, RouteCapabilities),
    "capabilities.probe": (ProbeParams, ModelFacts),
    "completion.stream": (CompletionStreamParams, CompletionStreamResult),
    "completion.tool_loop": (ToolLoopParams, ToolLoopResult),
    "completion.cancel": (CompletionCancelParams, CompletionCancelResult),
    "shutdown": (EmptyParams, None),
}
NOTIFICATIONS: dict[str, type[ContractModel]] = {
    "completion.event": CompletionEventParams,
    "completion.tool_result": ToolResultParams,
}

# JSON-RPC 2.0 error codes: the reserved range, plus GTA's own server errors.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
PROVIDER_ERROR = -32001
NOT_INITIALIZED = -32002
REQUEST_CANCELLED = -32800
