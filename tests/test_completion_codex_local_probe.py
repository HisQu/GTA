"""Codex App Server probe contract; no model turn or login is started."""

from __future__ import annotations

import asyncio
import json
import unittest
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, patch

from gta.completion.local import (
    CodexProbePolicy,
    LocalCliStatus,
    probe_codex_capability,
)


class FakeStdin:
    def __init__(self, process: FakeProcess) -> None:
        self.process = process

    def write(self, data: bytes) -> None:
        frame = json.loads(data)
        self.process.sent.append(frame)
        reply = self.process.answer(frame)
        for message in reply:
            self.process.stdout.feed_data((json.dumps(message) + "\n").encode())

    async def drain(self) -> None:
        pass

    def close(self) -> None:
        self.process.stdin_closed = True


class FakeProcess:
    def __init__(self, answer: Callable[[dict[str, Any]], list[dict[str, Any]]]) -> None:
        self.answer = answer
        self.sent: list[dict[str, Any]] = []
        self.stdout = asyncio.StreamReader()
        self.stdin = FakeStdin(self)
        self.stdin_closed = False
        self.returncode: int | None = None
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.terminate()

    async def wait(self) -> int:
        assert self.returncode is not None
        return self.returncode


def installed() -> LocalCliStatus:
    return LocalCliStatus(
        "openai", True, "0.158.0", "unknown", "unknown", "unverified",
        "capability_unverified",
    )


def response(frame: dict[str, Any]) -> list[dict[str, Any]]:
    method = frame.get("method")
    if method == "initialize":
        return [{"id": frame["id"], "result": {}}]
    if method == "account/read":
        return [{"id": frame["id"], "result": {
            "account": {"type": "chatgpt", "email": "private@example.com"},
            "requiresOpenaiAuth": True,
        }}]
    if method == "model/list":
        if frame["params"].get("cursor") == "next":
            return [{"id": frame["id"], "result": {"data": [
                {"model": "model-b", "displayName": "Model B", "hidden": False},
            ], "nextCursor": None}}]
        return [{"id": frame["id"], "result": {"data": [
            {"model": "model-a", "displayName": "Model A", "hidden": False},
            {"model": "secret-preview", "hidden": True},
        ], "nextCursor": "next"}}]
    return []


class CodexProbeTests(unittest.IsolatedAsyncioTestCase):
    async def run_probe(
        self, process: FakeProcess, *, policy: CodexProbePolicy | None = None,
    ) -> LocalCliStatus:
        with (
            patch("gta.completion.local.codex.probe_local_cli", new_callable=AsyncMock,
                  return_value=installed()),
            patch("gta.completion.local.codex.shutil.which", return_value="codex.cmd"),
            patch("gta.completion.local.codex.asyncio.create_subprocess_exec",
                  new_callable=AsyncMock, return_value=process) as spawn,
        ):
            status = await probe_codex_capability(
                policy=policy or CodexProbePolicy()
            )
        spawn.assert_awaited_once()
        self.assertEqual(spawn.await_args.args[:3], ("codex.cmd", "app-server", "--stdio"))
        self.assertTrue(process.stdin_closed)
        self.assertTrue(process.terminated)
        return status

    async def test_account_and_dynamic_models_are_observed_without_turn(self) -> None:
        process = FakeProcess(response)
        status = await self.run_probe(process)
        self.assertEqual((status.auth_state, status.auth_mode),
                         ("signed_in", "subscription"))
        self.assertEqual(status.capability_state, "unverified")
        self.assertEqual(status.reason_code, "execution_boundary_unverified")
        self.assertEqual([model.id for model in status.models], ["model-a", "model-b"])
        self.assertNotIn("private", repr(status))
        self.assertEqual([frame["method"] for frame in process.sent], [
            "initialize", "initialized", "account/read", "model/list", "model/list",
        ])
        self.assertEqual(process.sent[-1]["params"]["cursor"], "next")

    async def test_api_key_auth_is_not_subscription_or_completion_ready(self) -> None:
        def api_key(frame: dict[str, Any]) -> list[dict[str, Any]]:
            if frame.get("method") == "account/read":
                return [{"id": frame["id"], "result": {
                    "account": {"type": "apiKey"}, "requiresOpenaiAuth": True,
                }}]
            return response(frame)

        process = FakeProcess(api_key)
        status = await self.run_probe(process)
        self.assertEqual((status.auth_state, status.auth_mode), ("signed_in", "api_key"))
        self.assertEqual(status.models, ())
        self.assertNotIn("model/list", [frame["method"] for frame in process.sent])

    async def test_unexpected_execution_event_fails_closed(self) -> None:
        def tool_event(frame: dict[str, Any]) -> list[dict[str, Any]]:
            if frame.get("method") == "account/read":
                return [{"method": "item/started", "params": {"item": {
                    "type": "commandExecution",
                }}}, *response(frame)]
            return response(frame)

        status = await self.run_probe(FakeProcess(tool_event))
        self.assertEqual(status.reason_code, "app_server_probe_failed")
        self.assertEqual(status.auth_state, "unknown")

    async def test_disconnect_during_account_read_fails_closed(self) -> None:
        process: FakeProcess

        def disconnect(frame: dict[str, Any]) -> list[dict[str, Any]]:
            if frame.get("method") == "account/read":
                process.stdout.feed_eof()
                return []
            return response(frame)

        process = FakeProcess(disconnect)
        status = await self.run_probe(process)
        self.assertEqual(status.reason_code, "app_server_probe_failed")
        self.assertEqual(status.models, ())

    async def test_repeated_catalogue_cursor_fails_closed(self) -> None:
        def repeat(frame: dict[str, Any]) -> list[dict[str, Any]]:
            if frame.get("method") == "model/list" and frame["params"].get("cursor"):
                return [{"id": frame["id"], "result": {
                    "data": [], "nextCursor": "next",
                }}]
            return response(frame)

        status = await self.run_probe(FakeProcess(repeat))
        self.assertEqual(status.reason_code, "app_server_probe_failed")
        self.assertEqual(status.models, ())

    async def test_timeout_stops_process_without_login_or_model_turn(self) -> None:
        process = FakeProcess(lambda frame: [] if frame.get("method") == "account/read"
                              else response(frame))
        status = await self.run_probe(
            process, policy=CodexProbePolicy(total_seconds=0.02)
        )
        self.assertEqual(status.reason_code, "app_server_probe_failed")
        self.assertTrue(process.terminated)
        self.assertNotIn("turn/start", [frame["method"] for frame in process.sent])

    async def test_notification_drip_cannot_extend_total_deadline(self) -> None:
        producer: asyncio.Task[None] | None = None
        process: FakeProcess

        async def drip() -> None:
            while True:
                process.stdout.feed_data(
                    b'{"method":"account/updated","params":{}}\n'
                )
                await asyncio.sleep(0.001)

        def notifications(frame: dict[str, Any]) -> list[dict[str, Any]]:
            nonlocal producer
            if frame.get("method") == "account/read":
                producer = asyncio.create_task(drip())
                return []
            return response(frame)

        process = FakeProcess(notifications)
        try:
            status = await self.run_probe(
                process,
                policy=CodexProbePolicy(
                    total_seconds=0.03, max_messages_per_request=1000,
                ),
            )
        finally:
            if producer is not None:
                producer.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await producer
        self.assertEqual(status.reason_code, "app_server_probe_failed")
        self.assertTrue(process.terminated)

    def test_policy_rejects_unbounded_values(self) -> None:
        with self.assertRaises(ValueError):
            CodexProbePolicy(total_seconds=float("inf"))
        with self.assertRaises(ValueError):
            CodexProbePolicy(shutdown_seconds=0)
        with self.assertRaises(ValueError):
            CodexProbePolicy(max_messages_per_request=0)
        with self.assertRaises(ValueError):
            CodexProbePolicy(max_model_pages=True)

    async def test_cancel_stops_process(self) -> None:
        waiting = asyncio.Event()

        def pending(frame: dict[str, Any]) -> list[dict[str, Any]]:
            if frame.get("method") == "account/read":
                waiting.set()
                return []
            return response(frame)

        process = FakeProcess(pending)
        with (
            patch("gta.completion.local.codex.probe_local_cli", new_callable=AsyncMock,
                  return_value=installed()),
            patch("gta.completion.local.codex.shutil.which", return_value="codex.cmd"),
            patch("gta.completion.local.codex.asyncio.create_subprocess_exec",
                  new_callable=AsyncMock, return_value=process),
        ):
            task = asyncio.create_task(probe_codex_capability())
            await waiting.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(process.stdin_closed)
        self.assertTrue(process.terminated)
