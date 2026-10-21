"""A small MCP client over Streamable HTTP, for the tools of ``completion.tool_loop``.

It speaks MCP 2025-11-25 as a client: ``initialize``, ``notifications/initialized``,
``tools/list`` and ``tools/call``, each one JSON-RPC message per POST, with the
caller's bearer token. A server that returns ``Mcp-Session-Id`` gets it back on every
later request. Answers may be ``application/json`` or a ``text/event-stream`` whose
first message with the request's ID is the answer. The token is held in memory only.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
from pydantic import JsonValue

from gta.completion.errors import GTAProviderError
from gta.completion.models import ToolDefinition

PROTOCOL_VERSION = "2025-11-25"
CLIENT_NAME = "gta-tool-loop"


class McpUnavailableError(GTAProviderError):
    """The MCP server could not be reached or answered outside the protocol.

    Its message names no URL, token or server text.
    """

    code = "mcp_unavailable"


class McpClient:
    def __init__(self, url: str, token: str, *, timeout_seconds: float = 120) -> None:
        self._url = url
        self._headers = {"authorization": f"Bearer {token}", "accept": "application/json, text/event-stream",
                         "content-type": "application/json", "mcp-protocol-version": PROTOCOL_VERSION}
        self._http = httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=False)
        self._next_id = 0

    def __repr__(self) -> str:
        return "McpClient(<redacted>)"

    async def __aenter__(self) -> McpClient:
        await self._request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                           "clientInfo": {"name": CLIENT_NAME, "version": "1"}})
        await self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return self

    async def __aexit__(self, *_: object) -> None:
        await self._http.aclose()

    async def list_tools(self, allowed: tuple[str, ...]) -> tuple[ToolDefinition, ...]:
        """The allowed tools the server offers, sorted by name, so every request of a
        session starts with the same tool definitions (prompt caching)."""
        wanted = set(allowed)
        result = await self._request("tools/list", {})
        tools = result.get("tools")
        if not isinstance(tools, list):
            raise McpUnavailableError("The MCP server sent no tool list")
        offered = [
            ToolDefinition(name=tool["name"], description=str(tool.get("description") or ""),
                           parameters=tool.get("inputSchema") or {"type": "object"})
            for tool in tools if isinstance(tool, dict) and tool.get("name") in wanted
        ]
        return tuple(sorted(offered, key=lambda tool: tool.name))

    async def call_tool(self, name: str, arguments: dict[str, JsonValue]) -> tuple[str, bool]:
        """The tool's text content and whether it reported an error. A JSON-RPC error (an
        unknown tool, arguments that do not match) is a tool error too, so the model can
        correct its call in the same turn."""
        message = await self._exchange("tools/call", {"name": name, "arguments": arguments})
        error = message.get("error")
        if isinstance(error, dict):
            detail = json.dumps(error.get("data"), ensure_ascii=False) if "data" in error else ""
            return f"{error.get('message', 'The call was refused.')} {detail}".strip(), True
        result = message.get("result")
        if not isinstance(result, dict):
            raise McpUnavailableError("The MCP server answered tools/call without a result")
        content = result.get("content")
        parts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"] \
            if isinstance(content, list) else []
        if not parts and "structuredContent" in result:
            parts = [json.dumps(result["structuredContent"], ensure_ascii=False)]
        return "\n".join(parts), result.get("isError") is True

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        message = await self._exchange(method, params)
        if "error" in message or not isinstance(message.get("result"), dict):
            error = message.get("error")
            code = error.get("code") if isinstance(error, dict) else None
            raise McpUnavailableError(f"The MCP server refused {method} (code {code})")
        result: dict[str, Any] = message["result"]
        return result

    async def _exchange(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """The server's answer to one request; raises only when there is none."""
        self._next_id += 1
        request_id = self._next_id
        message = await self._post({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
                                   request_id)
        if message is None:
            raise McpUnavailableError(f"The MCP server sent no answer to {method}")
        return message

    async def _post(self, message: dict[str, Any], request_id: int | None = None) -> dict[str, Any] | None:
        try:
            response = await self._http.post(self._url, headers=self._headers, content=json.dumps(message))
        except httpx.HTTPError:
            raise McpUnavailableError("The MCP server could not be reached") from None
        session = response.headers.get("mcp-session-id")
        if session:
            self._headers["mcp-session-id"] = session
        if request_id is None:
            return None
        if response.status_code != 200:
            raise McpUnavailableError(f"The MCP server answered HTTP {response.status_code}")
        if response.headers.get("content-type", "").startswith("text/event-stream"):
            return _answer_in_stream(response.text, request_id)
        try:
            decoded = response.json()
        except ValueError:
            raise McpUnavailableError("The MCP server sent no JSON") from None
        return decoded if isinstance(decoded, dict) else None


def _answer_in_stream(text: str, request_id: int) -> dict[str, Any] | None:
    for block in text.split("\n\n"):
        data = "\n".join(line[5:].lstrip() for line in block.splitlines() if line.startswith("data:"))
        if not data:
            continue
        try:
            message = json.loads(data)
        except ValueError:
            continue
        if isinstance(message, dict) and message.get("id") == request_id:
            return message
    return None
