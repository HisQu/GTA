"""In-memory App Server process; never executes a provider request."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from gta.completion import CompletionRequest, Message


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
    if method == "thread/start":
        params = frame["params"]
        return [{"id": frame["id"], "result": {
            "model": params["model"], "modelProvider": "openai", "cwd": params["cwd"],
            "approvalPolicy": "never", "sandbox": {"type": "readOnly", "networkAccess": False},
            "instructionSources": [], "thread": {"id": "thread-1"},
        }}]
    if method == "turn/start":
        return turn_frames(frame)
    return []




def turn_frames(frame: dict[str, Any]) -> list[dict[str, Any]]:
    identity = {"threadId": "thread-1", "turnId": "turn-1"}
    return [
        {"id": frame["id"], "result": {"turn": {"id": "turn-1", "status": "inProgress"}}},
        {"method": "turn/started", "params": {"threadId": "thread-1", "turn": {"id": "turn-1"}}},
        {"method": "thread/tokenUsage/updated", "params": {**identity, "tokenUsage": {
            "total": {"inputTokens": 20, "outputTokens": 7, "cachedInputTokens": 4},
            "last": {"inputTokens": 2, "outputTokens": 1, "cachedInputTokens": 0},
        }}},
        {"method": "item/completed", "params": {**identity, "item": {
            "type": "agentMessage", "id": "answer-1", "phase": "final_answer", "text": "Gr\u00fc\u00dfe",
        }}},
        {"method": "turn/completed", "params": {"threadId": "thread-1", "turn": {
            "id": "turn-1", "status": "completed", "error": None, "items": [],
        }}},
    ]


def completion_request(**updates):
    return CompletionRequest(provider="openai", connection_mode="local", model="model-a",
                             messages=(Message(role="user", content="Hallo"),), **updates)
