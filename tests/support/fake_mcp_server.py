"""A loopback MCP server over Streamable HTTP, for ``completion.tool_loop`` tests.

It offers ``echo`` and ``hidden``; ``echo`` answers "echoed <value>", and without a
``value`` a JSON-RPC invalid-params error, as DMW's endpoint does. It records the
``authorization`` header and the method of every request.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

TOOLS = [
    {"name": "hidden", "description": "Not allowed", "inputSchema": {"type": "object"}},
    {"name": "echo", "description": "Echo a value",
     "inputSchema": {"type": "object", "properties": {"value": {"type": "string"}}}},
]


class FakeMcpServer:
    def __init__(self) -> None:
        self.authorizations: list[str] = []
        self.methods: list[str] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: object) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                message = json.loads(self.rfile.read(int(self.headers.get("content-length", "0"))))
                server.authorizations.append(self.headers.get("authorization", ""))
                server.methods.append(message["method"])
                if "id" not in message:
                    self.send_response(202)
                    self.end_headers()
                    return
                result: dict[str, Any] = {}
                if message["method"] == "initialize":
                    result = {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}},
                              "serverInfo": {"name": "fake", "version": "1"}}
                elif message["method"] == "tools/list":
                    result = {"tools": TOOLS}
                elif message["method"] == "tools/call" and "value" not in message["params"]["arguments"]:
                    self._reply({"jsonrpc": "2.0", "id": message["id"], "error": {
                        "code": -32602, "message": "Arguments do not match the tool.",
                        "data": [{"location": "value", "problem": "Field required"}]}})
                    return
                elif message["method"] == "tools/call":
                    value = message["params"]["arguments"]["value"]
                    result = {"content": [{"type": "text", "text": f"echoed {value}"}], "isError": False}
                self._reply({"jsonrpc": "2.0", "id": message["id"], "result": result})

            def _reply(self, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._http.daemon_threads = True
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._http.server_address[1]}/mcp"

    def __enter__(self) -> FakeMcpServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._http.shutdown()
        self._http.server_close()
