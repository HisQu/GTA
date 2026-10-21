"""A loopback OpenAI-compatible Chat Completions server for end-to-end tests.

Model names choose the behaviour: ``fast`` streams "Hello"; ``slow`` streams one
chunk and then holds the stream open until the client disconnects; ``broke``
answers 429 with KISSKI's monthly quota exhausted; ``tooly`` calls whatever tool
it is offered, and answers "Done: <result>" once the last message is a tool result. ``GET /v1/models`` lists these models. ``tools_sent`` records the
``tools`` of every completion request, or ``None`` when it had none.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODELS = ("broke", "fast", "slow", "tooly")


def _chunk(model: str, delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {"id": "chunk", "object": "chat.completion.chunk", "created": 0, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def _usage(model: str) -> dict[str, Any]:
    return {"id": "chunk", "object": "chat.completion.chunk", "created": 0, "model": model, "choices": [],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}


class FakeChatServer:
    def __init__(self) -> None:
        self.disconnected = threading.Event()
        self.authorizations: list[str] = []
        self.tools_sent: list[Any] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: object) -> None:
                pass

            def _json(self, status: int, body: dict[str, Any], headers: dict[str, str] | None = None) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            def _event(self, payload: dict[str, Any] | str) -> None:
                text = payload if isinstance(payload, str) else json.dumps(payload)
                self.wfile.write(f"data: {text}\n\n".encode())
                self.wfile.flush()

            def do_GET(self) -> None:  # noqa: N802
                self._json(200, {"object": "list", "data": [
                    {"id": model, "object": "model", "created": 0, "owned_by": "fixture"} for model in MODELS]})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("content-length", "0"))
                request = json.loads(self.rfile.read(length))
                server.authorizations.append(self.headers.get("authorization", ""))
                server.tools_sent.append(request.get("tools"))
                model = request["model"]
                if model == "broke":
                    self._json(429, {"error": {"message": "quota", "type": "rate_limit"}}, {
                        "x-ratelimit-remaining-month": "0", "x-ratelimit-remaining-minute": "3",
                        "ratelimit-reset": "86400"})
                    return
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                try:
                    last = request["messages"][-1]
                    if model == "tooly" and last.get("role") == "tool":
                        self._event(_chunk(model, {"role": "assistant", "content": f"Done: {last['content']}"}))
                        self._event(_chunk(model, {}, "stop"))
                    elif model == "tooly" and request.get("tools"):
                        name = request["tools"][0]["function"]["name"]
                        self._event(_chunk(model, {"role": "assistant", "tool_calls": [{
                            "index": 0, "id": "call_1", "type": "function",
                            "function": {"name": name, "arguments": '{"value": "ok"}'}}]}))
                        self._event(_chunk(model, {}, "tool_calls"))
                    elif model == "slow":
                        self._event(_chunk(model, {"role": "assistant", "content": "Wait"}))
                        deadline = time.monotonic() + 15
                        while time.monotonic() < deadline:
                            time.sleep(0.05)
                            self.wfile.write(b": keep-alive\n\n")
                            self.wfile.flush()
                        return
                    else:
                        self._event(_chunk(model, {"role": "assistant", "content": "Hel"}))
                        self._event(_chunk(model, {"content": "lo"}))
                        self._event(_chunk(model, {}, "stop"))
                    self._event(_usage(model))
                    self._event("[DONE]")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    server.disconnected.set()

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._http.daemon_threads = True
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._http.server_address[1]}/v1"

    def __enter__(self) -> FakeChatServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._http.shutdown()
        self._http.server_close()
