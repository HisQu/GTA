"""``gta serve --stdio`` in a subprocess, against a loopback fake provider."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from tests.support.fake_chat_server import FakeChatServer
from tests.support.fake_mcp_server import FakeMcpServer

SECRET = "fixture-secret-key"
MCP_TOKEN = "fixture-mcp-token"
PROVIDER_ENVIRONMENT = ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "KISSKI_API_KEY",
                        "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")


class ServerProcess:
    def __init__(self, *arguments: str) -> None:
        environment = {name: value for name, value in os.environ.items() if name not in PROVIDER_ENVIRONMENT}
        environment["PYTHONUNBUFFERED"] = "1"
        self.process = subprocess.Popen(
            [sys.executable, "-m", "gta", *arguments], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=environment)
        self.lines: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.raw: list[bytes] = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.raw.append(line)
            self.lines.put(json.loads(line))
        self.lines.put(None)

    def send(self, message: dict[str, Any]) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(message).encode() + b"\n")
        self.process.stdin.flush()

    def request(self, request_id: int, method: str, params: dict[str, Any] | None = None) -> None:
        self.send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})

    def until(self, predicate: Any, timeout: float = 20) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """The first message matching ``predicate`` and the messages seen before it."""
        seen: list[dict[str, Any]] = []
        while True:
            message = self.lines.get(timeout=timeout)
            if message is None:
                raise AssertionError(f"Server closed its output; stderr: {self.stderr()}")
            if predicate(message):
                return message, seen
            seen.append(message)

    def reply(self, request_id: int, timeout: float = 20) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return self.until(lambda message: message.get("id") == request_id, timeout)

    def stderr(self) -> str:
        return self.process.stderr.read().decode(errors="replace") if self.process.poll() is not None else ""

    def close_input(self) -> int:
        assert self.process.stdin is not None
        self.process.stdin.close()
        return self.process.wait(timeout=20)

    def kill(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=10)


class StdioServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = tempfile.TemporaryDirectory(prefix="gta-serve-cache-")
        self.provider = FakeChatServer().__enter__()
        self.server = ServerProcess("serve", "--stdio", "--cache-dir", self.cache.name)

    def tearDown(self) -> None:
        self.server.kill()
        for stream in (self.server.process.stdout, self.server.process.stderr, self.server.process.stdin):
            if stream is not None and not stream.closed:
                stream.close()
        self.provider.__exit__()
        self.cache.cleanup()

    def initialize(self, contract_version: str = "1.0.0", **route: Any) -> dict[str, Any]:
        self.server.request(1, "initialize", {
            "contract_version": contract_version, "client": {"name": "test"},
            "routes": [{"id": "kisski-local", "provider": "kisski", "base_url": self.provider.base_url,
                        "credentials": {"api_key": SECRET}, "key_fingerprint": "fp-1", **route}],
        })
        reply, _ = self.server.reply(1)
        return reply

    def test_full_session_over_stdio(self) -> None:
        self.server.request(0, "routes.status")
        early, _ = self.server.reply(0)
        self.assertEqual(early["error"]["code"], -32002)

        result = self.initialize()["result"]
        # A 1.0 caller is still served: 1.1 only added optional fields.
        self.assertEqual((result["contract_version"], result["routes"]), ("1.2.0", ["kisski-local"]))
        self.assertEqual([item["namespace"] for item in result["reserved"]], ["session", "batch"])

        stream = {"route_id": "kisski-local", "request": {
            "provider": "kisski", "model": "fast", "messages": [{"role": "user", "content": "Hi"}]}}
        self.server.request(2, "completion.stream", stream)
        reply, notes = self.server.reply(2)
        self.assertEqual(reply["result"]["response"]["message"]["content"], "Hello")
        events = [note["params"]["event"] for note in notes if note.get("method") == "completion.event"]
        self.assertEqual([event["type"] for event in events], ["text_delta", "text_delta", "usage"])
        self.assertTrue(all(note["params"]["request_id"] == 2 for note in notes))
        self.assertEqual(self.provider.authorizations[-1], f"Bearer {SECRET}")

        self.server.request(3, "capabilities.discover", {"route_id": "kisski-local"})
        discovered, _ = self.server.reply(3)
        self.assertEqual([model["model"] for model in discovered["result"]["models"]],
                         ["broke", "fast", "slow", "tooly"])
        self.server.request(4, "capabilities.probe", {"route_id": "kisski-local", "model": "tooly"})
        probed, _ = self.server.reply(4)
        self.assertEqual(probed["result"]["native_tool_calls"], {
            "value": True, "source": "probed", "learned_at": probed["result"]["native_tool_calls"]["learned_at"]})

        slow = dict(stream, request=dict(stream["request"], model="slow"))
        self.server.request(5, "completion.stream", slow)
        self.server.until(lambda message: message.get("method") == "completion.event")
        self.server.request(6, "completion.cancel", {"request_id": 5})
        replies: dict[int, dict[str, Any]] = {}
        while len(replies) < 2:
            message, _ = self.server.until(lambda message: message.get("id") in (5, 6))
            replies[message["id"]] = message
        self.assertEqual(replies[6]["result"], {"cancelled": True})
        self.assertEqual(replies[5]["error"]["code"], -32800)
        self.assertTrue(self.provider.disconnected.wait(10), "the provider stream stayed open")

        broke = dict(stream, request=dict(stream["request"], model="broke"))
        self.server.request(7, "completion.stream", broke)
        failed, _ = self.server.reply(7)
        self.assertEqual(failed["error"]["code"], -32001)
        self.assertEqual(failed["error"]["data"]["gta_code"], "insufficient_credits")
        self.assertEqual(failed["error"]["data"]["retry_after_seconds"], 86400)
        self.server.request(8, "routes.status")
        status, _ = self.server.reply(8)
        self.assertEqual(status["result"]["routes"][0]["status"]["state"], "insufficient_credits")

        self.server.request(9, "session.new", {})
        reserved, _ = self.server.reply(9)
        self.assertEqual((reserved["error"]["code"], reserved["error"]["data"]["gta_code"]),
                         (-32601, "reserved_method"))
        self.server.request(10, "completion.stream", {"route_id": "kisski-local", "request": {"model": 1}})
        invalid, _ = self.server.reply(10)
        self.assertEqual(invalid["error"]["code"], -32602)

        self.assertEqual(self.server.close_input(), 0)
        output = b"".join(self.server.raw)
        self.assertNotIn(SECRET.encode(), output)
        cached = b"".join(path.read_bytes() for path in Path(self.cache.name).glob("*.json"))
        self.assertNotIn(SECRET.encode(), cached)

    def test_tool_strict_reaches_the_function_object_only_when_set(self) -> None:
        self.assertEqual(self.initialize("1.1.0", native_tools=True)["result"]["contract_version"], "1.2.0")
        schema = {"type": "object", "properties": {"value": {"type": "string"}}}
        tools = [{"name": "echo", "description": "Echo", "parameters": schema, "strict": False},
                 {"name": "note", "description": "Note", "parameters": schema}]
        self.server.request(2, "completion.stream", {"route_id": "kisski-local", "request": {
            "provider": "kisski", "model": "tooly", "tools": tools,
            "messages": [{"role": "user", "content": "Echo ok"}]}})
        reply, _ = self.server.reply(2)
        self.assertEqual(reply["result"]["response"]["message"]["tool_calls"][0]["name"], "echo")
        sent = [tool["function"] for tool in self.provider.tools_sent[-1]]
        self.assertEqual([function.get("strict", "omitted") for function in sent], [False, "omitted"])

    def test_tool_loop_runs_mcp_tools_until_the_model_answers(self) -> None:
        self.initialize("1.2.0")
        with FakeMcpServer() as mcp:
            self.server.request(2, "completion.tool_loop", {
                "route_id": "kisski-local",
                "request": {"provider": "kisski", "model": "tooly",
                            "messages": [{"role": "user", "content": "Echo ok"}]},
                "mcp": {"url": mcp.url, "token": MCP_TOKEN},
                "allowed_tools": ["echo"], "maximum_tool_rounds": 3})
            reply, notes = self.server.reply(2)
        result = reply["result"]
        self.assertEqual(result["stop_reason"], "end_turn")
        self.assertEqual([message["role"] for message in result["messages"]], ["assistant", "tool", "assistant"])
        self.assertEqual(result["messages"][0]["tool_calls"][0]["name"], "echo")
        self.assertEqual(result["messages"][1]["content"], "echoed ok")
        self.assertEqual(result["messages"][2]["content"], "Done: echoed ok")
        self.assertEqual(len(result["usage"]), 2)
        # Only the allowed tool is offered, natively: the probe before the loop saw a native call.
        offered = [[tool["function"]["name"] for tool in tools or []] for tools in self.provider.tools_sent]
        self.assertEqual(offered[-2:], [["echo"], ["echo"]])
        results = [note["params"] for note in notes if note.get("method") == "completion.tool_result"]
        self.assertEqual(results, [{"request_id": 2, "tool_call_id": "call_1", "name": "echo", "is_error": False}])
        self.assertEqual(mcp.methods, ["initialize", "notifications/initialized", "tools/list", "tools/call"])
        self.assertEqual(set(mcp.authorizations), {f"Bearer {MCP_TOKEN}"})
        self.assertNotIn(SECRET.encode(), b"".join(self.server.raw))
        self.assertNotIn(MCP_TOKEN.encode(), b"".join(self.server.raw))

    def test_tool_loop_reports_an_unreachable_mcp_server(self) -> None:
        self.initialize("1.2.0")
        self.server.request(2, "completion.tool_loop", {
            "route_id": "kisski-local",
            "request": {"provider": "kisski", "model": "fast", "messages": [{"role": "user", "content": "Hi"}]},
            "mcp": {"url": "http://127.0.0.1:9/mcp", "token": MCP_TOKEN},
            "allowed_tools": ["echo"], "maximum_tool_rounds": 1})
        reply, _ = self.server.reply(2)
        self.assertEqual(reply["error"]["code"], -32001)
        self.assertEqual(reply["error"]["data"]["gta_code"], "mcp_unavailable")
        self.assertEqual(reply["error"]["data"]["loop_usage"], [])

    def test_shutdown_replies_and_exits(self) -> None:
        self.initialize()
        self.server.request(2, "shutdown")
        reply, _ = self.server.reply(2)
        self.assertEqual(reply, {"jsonrpc": "2.0", "id": 2, "result": None})
        self.assertEqual(self.server.process.wait(timeout=20), 0)


class McpClientTests(unittest.TestCase):
    def test_arguments_the_server_refuses_come_back_as_a_tool_error(self) -> None:
        from gta.serve.mcp_client import McpClient

        async def call() -> tuple[str, bool]:
            async with McpClient(mcp.url, MCP_TOKEN) as tools:
                return await tools.call_tool("echo", {})

        with FakeMcpServer() as mcp:
            text, is_error = asyncio.run(call())
        self.assertTrue(is_error)
        self.assertIn("Arguments do not match the tool.", text)
        self.assertIn("Field required", text)


class SchemaExportTests(unittest.TestCase):
    def test_export_writes_a_versioned_contract(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gta-schema-") as folder:
            subprocess.run([sys.executable, "-m", "gta", "schema", "export", folder], check=True,
                           capture_output=True)
            index = json.loads((Path(folder) / "contract.json").read_text(encoding="utf-8"))
            self.assertEqual(index["contract_version"], "1.2.0")
            self.assertEqual(sorted(index["methods"]), sorted([
                "initialize", "routes.status", "capabilities.discover", "capabilities.probe",
                "completion.stream", "completion.tool_loop", "completion.cancel", "shutdown"]))
            self.assertEqual([item["namespace"] for item in index["reserved"]], ["session", "batch"])
            referenced = {name for method in index["methods"].values() for name in method.values() if name}
            referenced |= set(index["notifications"].values()) | {index["events"], index["error_data"]}
            for name in referenced:
                schema = json.loads((Path(folder) / name).read_text(encoding="utf-8"))
                self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
            event = json.loads((Path(folder) / index["events"]).read_text(encoding="utf-8"))
            self.assertIn("text_delta", json.dumps(event))
            request = json.loads((Path(folder) / index["methods"]["completion.stream"]["params"])
                                 .read_text(encoding="utf-8"))
            self.assertIn("CompletionRequest", json.dumps(request))
            strict = request["$defs"]["ToolDefinition"]["properties"]["strict"]
            self.assertEqual(strict["default"], None)
            self.assertNotIn("strict", request["$defs"]["ToolDefinition"]["required"])


if __name__ == "__main__":
    unittest.main()
