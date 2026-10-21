"""``gta serve --stdio``: JSON-RPC 2.0 over newline-delimited JSON, as ACP frames it.

Each line on stdin is one JSON-RPC message; each line on stdout is one reply or
notification. Requests run concurrently, so ``completion.cancel`` can reach a
running ``completion.stream``. The server exits cleanly after ``shutdown`` or when
stdin closes. It logs nothing; credentials stay in memory and never reach output.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from gta.completion.discovery import CapabilityDiscovery, RouteStatusBoard
from gta.completion.errors import (
    ContextTooLongError,
    GTAProviderError,
    InsufficientCreditsError,
    OutputLimitReachedError,
    RateLimitedError,
)
from gta.completion.events import ResponseEvent, close_events
from gta.completion.models import ContractModel
from gta.completion.runtime import _gta_identity
from gta.completion.service import Credentials

from . import contract
from .contract import (
    CONTRACT_VERSION,
    JSONRPC_VERSION,
    RESERVED_NAMESPACES,
    CompletionCancelParams,
    CompletionCancelResult,
    CompletionEventParams,
    CompletionStreamParams,
    CompletionStreamResult,
    DiscoverParams,
    ErrorData,
    InitializeParams,
    InitializeResult,
    ProbeParams,
    ProviderInfo,
    RoutesStatusParams,
    RoutesStatusResult,
    RouteStatusEntry,
    ToolLoopParams,
    ToolLoopResult,
    ToolResultParams,
)
from .mcp_client import McpClient
from .routes import AdapterFactory, RouteRegistry
from .tool_loop import ToolLoopFailedError, run_tool_loop

MAX_LINE_BYTES = 64 * 1024 * 1024
RequestId = str | int


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: ErrorData | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


def error_data(error: GTAProviderError) -> ErrorData:
    """Only GTA's own sanitized facts; provider text never gets here."""
    if isinstance(error, ToolLoopFailedError):
        return error_data(error.cause).model_copy(update={"loop_usage": error.usage})
    data: dict[str, Any] = {"gta_code": error.code}
    if isinstance(error, (RateLimitedError, InsufficientCreditsError)):
        data["retry_after_seconds"] = error.retry_after
    if isinstance(error, ContextTooLongError):
        data.update(context_window_tokens=error.context_window_tokens, prompt_tokens=error.prompt_tokens)
    if isinstance(error, OutputLimitReachedError):
        data.update(provider_reason=error.provider_reason, partial=error.partial, usage=error.usage,
                    output_budget=error.output_budget)
    return ErrorData(**data)


async def stdin_lines() -> AsyncIterator[bytes]:
    """Lines from stdin, read on a thread so Windows pipe handles work too.

    The thread reads the raw descriptor, not ``sys.stdin.buffer``: a daemon thread
    blocked inside a buffered reader's lock aborts interpreter shutdown.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    descriptor = sys.stdin.fileno()

    def hand_over(line: bytes | None) -> bool:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, line)
        except RuntimeError:  # the server has already stopped
            return False
        return True

    def read() -> None:
        pending = b""
        while chunk := os.read(descriptor, 1 << 16):
            pending += chunk
            *lines, pending = pending.split(b"\n")
            if len(pending) > MAX_LINE_BYTES:
                lines.append(pending)
                pending = b""
            for line in lines:
                if not hand_over(line + b"\n"):
                    return
        if pending:
            hand_over(pending)
        hand_over(None)

    threading.Thread(target=read, name="gta-stdin", daemon=True).start()
    while (line := await queue.get()) is not None:
        yield line


class StdioServer:
    def __init__(
        self, *, write: Callable[[bytes], None], cache_dir: Path | None = None,
        adapters: Mapping[str, AdapterFactory] | None = None,
    ) -> None:
        self._write = write
        self.status = RouteStatusBoard()
        self.routes = RouteRegistry(status=self.status, cache_dir=cache_dir, adapters=adapters)
        self._initialized = False
        self._stopping = asyncio.Event()
        self._tasks: set[asyncio.Task[None]] = set()
        self._streams: dict[RequestId, asyncio.Task[Any]] = {}
        self._cancelled: set[RequestId] = set()

    # --- framing -----------------------------------------------------------

    def _send(self, message: dict[str, Any]) -> None:
        self._write(json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")

    def _reply(self, request_id: RequestId, result: ContractModel | None) -> None:
        self._send({"jsonrpc": JSONRPC_VERSION, "id": request_id,
                    "result": result.to_dict() if result is not None else None})

    def _fail(self, request_id: RequestId | None, error: RpcError) -> None:
        body: dict[str, Any] = {"code": error.code, "message": str(error)}
        if error.data is not None:
            body["data"] = error.data.model_dump(mode="json", exclude_none=True)
        self._send({"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": body})

    def _notify(self, method: str, params: ContractModel) -> None:
        self._send({"jsonrpc": JSONRPC_VERSION, "method": method, "params": params.to_dict()})

    # --- loop --------------------------------------------------------------

    async def serve(self, lines: AsyncIterator[bytes]) -> None:
        reading = asyncio.ensure_future(self._read(lines))
        stopping = asyncio.ensure_future(self._stopping.wait())
        await asyncio.wait({reading, stopping}, return_when=asyncio.FIRST_COMPLETED)
        for waiter in (reading, stopping):
            waiter.cancel()
        await asyncio.gather(reading, stopping, return_exceptions=True)
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.routes.close()

    async def _read(self, lines: AsyncIterator[bytes]) -> None:
        async for line in lines:
            if not line.strip():
                continue
            task = asyncio.ensure_future(self._dispatch(line))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _dispatch(self, line: bytes) -> None:
        if len(line) > MAX_LINE_BYTES:
            self._fail(None, RpcError(contract.PARSE_ERROR, "Message too large"))
            return
        try:
            message = json.loads(line)
        except ValueError:
            self._fail(None, RpcError(contract.PARSE_ERROR, "Parse error"))
            return
        request_id = message.get("id") if isinstance(message, dict) else None
        if not isinstance(request_id, (str, int)) or isinstance(request_id, bool):
            request_id = None
        if (
            not isinstance(message, dict) or message.get("jsonrpc") != JSONRPC_VERSION
            or not isinstance(message.get("method"), str)
        ):
            self._fail(request_id, RpcError(contract.INVALID_REQUEST, "Invalid request"))
            return
        method, params = message["method"], message.get("params", {})
        try:
            result = await self._call(method, params, request_id)
        except RpcError as error:
            if request_id is not None:
                self._fail(request_id, error)
            return
        if request_id is not None:
            self._reply(request_id, result)

    async def _call(self, method: str, params: Any, request_id: RequestId | None) -> ContractModel | None:
        if method not in contract.METHODS:
            namespace = method.split(".", 1)[0]
            reserved = next((item for item in RESERVED_NAMESPACES if item.namespace == namespace), None)
            raise RpcError(contract.METHOD_NOT_FOUND, f"Method not found: {method}",
                           ErrorData(gta_code="reserved_method" if reserved else "unknown_method",
                                     detail=reserved.purpose if reserved else None))
        if not self._initialized and method not in ("initialize", "shutdown"):
            raise RpcError(contract.NOT_INITIALIZED, "Call initialize first",
                           ErrorData(gta_code="not_initialized"))
        params_type = contract.METHODS[method][0]
        try:
            # JSON mode, as for request_from_dict: arrays are valid tuples there.
            parsed = params_type.model_validate_json(json.dumps(params if params is not None else {}))
        except ValidationError as error:
            raise RpcError(contract.INVALID_PARAMS, "Invalid params", ErrorData(
                gta_code="invalid_params",
                detail=json.loads(error.json(include_input=False, include_url=False)))) from None
        try:
            return await self._handle(method, parsed, request_id)
        except asyncio.CancelledError:
            if request_id is not None and request_id in self._cancelled:
                self._cancelled.discard(request_id)
                raise RpcError(contract.REQUEST_CANCELLED, "Request cancelled",
                               ErrorData(gta_code="cancelled")) from None
            raise
        except GTAProviderError as error:
            raise RpcError(contract.PROVIDER_ERROR, str(error), error_data(error)) from None
        except RpcError:
            raise
        except Exception:
            raise RpcError(contract.INTERNAL_ERROR, "Internal error",
                           ErrorData(gta_code="internal")) from None

    # --- methods -----------------------------------------------------------

    async def _handle(self, method: str, params: Any, request_id: RequestId | None) -> ContractModel | None:
        if method == "initialize":
            return self._initialize(params)
        if method == "shutdown":
            self._stopping.set()
            return None
        if method == "routes.status":
            return self._routes_status(params)
        if method == "capabilities.discover":
            assert isinstance(params, DiscoverParams)
            discovery = self._discovery()
            return await discovery.discover(
                self.routes.route(params.route_id),
                self.routes.credentials(params.route_id, params.credentials),
                key_fingerprint=self.routes.key_fingerprint(params.route_id), force=params.force)
        if method == "capabilities.probe":
            assert isinstance(params, ProbeParams)
            return await self._discovery().probe(
                self.routes.route(params.route_id), params.model,
                self.routes.credentials(params.route_id, params.credentials),
                key_fingerprint=self.routes.key_fingerprint(params.route_id), force=params.force)
        if method == "completion.stream":
            assert isinstance(params, CompletionStreamParams)
            return await self._stream(params, request_id)
        if method == "completion.tool_loop":
            assert isinstance(params, ToolLoopParams)
            return await self._tool_loop(params, request_id)
        if method == "completion.cancel":
            assert isinstance(params, CompletionCancelParams)
            return self._cancel(params)
        raise AssertionError(f"Unhandled method {method}")

    def _initialize(self, params: InitializeParams) -> InitializeResult:
        if params.contract_version.split(".")[0] != CONTRACT_VERSION.split(".")[0]:
            raise RpcError(contract.INVALID_PARAMS, "Unsupported contract version", ErrorData(
                gta_code="contract_version_mismatch", detail=CONTRACT_VERSION))
        from gta.completion.providers import ADAPTER_VERSIONS

        self.routes.configure(params.routes)
        self._initialized = True
        version, revision = _gta_identity()
        return InitializeResult(
            gta_version=version, gta_revision=revision, contract_version=CONTRACT_VERSION,
            providers=tuple(ProviderInfo(id=provider, adapter_version=adapter_version)
                            for provider, adapter_version in sorted(ADAPTER_VERSIONS.items())),
            routes=self.routes.route_ids, reserved=RESERVED_NAMESPACES,
        )

    def _routes_status(self, params: RoutesStatusParams) -> RoutesStatusResult:
        route_ids = params.route_ids if params.route_ids is not None else self.routes.route_ids
        return RoutesStatusResult(routes=tuple(
            RouteStatusEntry(route_id=route_id, status=self.status.latest(route_id)) for route_id in route_ids))

    def _discovery(self) -> CapabilityDiscovery:
        if self.routes.discovery is None:
            raise RpcError(contract.INVALID_PARAMS, "Start the server with --cache-dir for discovery",
                           ErrorData(gta_code="discovery_unavailable"))
        return self.routes.discovery

    async def _stream(self, params: CompletionStreamParams, request_id: RequestId | None) -> CompletionStreamResult:
        if request_id is None:
            raise RpcError(contract.INVALID_REQUEST, "completion.stream needs a request id")
        if request_id in self._streams:
            raise RpcError(contract.INVALID_REQUEST, "Request id already streaming")
        task = asyncio.current_task()
        assert task is not None
        self._streams[request_id] = task
        request = params.request
        native = self.routes.native_tools(params.route_id, request.model)
        service = self.routes.service(params.route_id, native_tools=native)
        events = service.stream(request, self.routes.credentials(params.route_id, params.credentials),
                                deadline_seconds=params.deadline_seconds, route_id=params.route_id)
        try:
            async for event in events:
                if isinstance(event, ResponseEvent):
                    return CompletionStreamResult(response=event.response)
                self._notify("completion.event", CompletionEventParams(request_id=request_id, event=event))
            raise RpcError(contract.INTERNAL_ERROR, "Stream ended without a response")
        except ContextTooLongError as error:
            discovery = self.routes.discovery
            if discovery is not None and error.context_window_tokens is not None:
                discovery.observe_context_window(self.routes.route(params.route_id), request.model,
                                                 error.context_window_tokens)
            raise
        finally:
            self._streams.pop(request_id, None)
            await close_events(events)

    async def _tool_loop(self, params: ToolLoopParams, request_id: RequestId | None) -> ToolLoopResult:
        if request_id is None:
            raise RpcError(contract.INVALID_REQUEST, "completion.tool_loop needs a request id")
        if request_id in self._streams:
            raise RpcError(contract.INVALID_REQUEST, "Request id already streaming")
        task = asyncio.current_task()
        assert task is not None
        self._streams[request_id] = task
        try:
            credentials = self.routes.credentials(params.route_id, params.credentials)
            native = await self._native_tools(params, credentials) if params.allowed_tools else True
            service = self.routes.service(params.route_id, native_tools=native)
            async with McpClient(params.mcp.url, params.mcp.token) as tools:
                return await run_tool_loop(
                    params.request, tools, allowed_tools=params.allowed_tools,
                    maximum_tool_rounds=params.maximum_tool_rounds,
                    tool_mode="native" if native else "emulated",
                    open_stream=lambda request: service.stream(
                        request, credentials, deadline_seconds=params.deadline_seconds, route_id=params.route_id),
                    on_event=lambda event: self._notify(
                        "completion.event", CompletionEventParams(request_id=request_id, event=event)),
                    on_tool_result=lambda call_id, name, is_error: self._notify(
                        "completion.tool_result",
                        ToolResultParams(request_id=request_id, tool_call_id=call_id, name=name, is_error=is_error)),
                )
        except GTAProviderError as error:
            # Failures before the first model call carry an empty usage list too.
            if isinstance(error, ToolLoopFailedError):
                raise
            raise ToolLoopFailedError(error, ()) from None
        finally:
            self._streams.pop(request_id, None)

    async def _native_tools(self, params: ToolLoopParams, credentials: Credentials) -> bool:
        """Native tool calls where the route or a probe saw them; the probe runs once per
        model and key, and its answer is cached."""
        model = params.request.model
        if self.routes.native_tools(params.route_id, model):
            return True
        discovery = self.routes.discovery
        if discovery is None or self.routes.config(params.route_id).key_fingerprint is None:
            return False
        facts = await discovery.probe(self.routes.route(params.route_id), model, credentials,
                                      key_fingerprint=self.routes.key_fingerprint(params.route_id), force=False)
        return facts.native_tool_calls.value is True

    def _cancel(self, params: CompletionCancelParams) -> CompletionCancelResult:
        task = self._streams.get(params.request_id)
        if task is None or task.done():
            return CompletionCancelResult(cancelled=False)
        self._cancelled.add(params.request_id)
        task.cancel()
        return CompletionCancelResult(cancelled=True)


def run_stdio(cache_dir: Path | None = None) -> int:
    """Serve on this process's stdin and stdout until shutdown or end of input."""
    protocol_out = sys.stdout.buffer
    # Only protocol lines may reach stdout; anything else printed goes to stderr.
    sys.stdout = sys.stderr

    def write(data: bytes) -> None:
        protocol_out.write(data)
        protocol_out.flush()

    async def main() -> None:
        await StdioServer(write=write, cache_dir=cache_dir).serve(stdin_lines())

    asyncio.run(main())
    return 0
