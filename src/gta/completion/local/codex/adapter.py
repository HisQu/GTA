"""Tool-free Codex completion through the exact verified native App Server."""

from __future__ import annotations

import asyncio
import math
from typing import Any

from ...errors import (
    GTAProviderError,
    InvalidRequestError,
    ProviderCleanupError,
    UnavailableError,
)
from ...models import CompletionRequest, CompletionResponse, Message, Usage
from ...runtime import completion_runtime_facts
from ...service import Credentials
from ..transcript import system_prompt, transcript_prompt
from . import protocol
from .profile import CodexLocalProfile
from .session import RestrictedCodexSession

_PASSIVE_EVENTS = frozenset({
    "account/rateLimits/updated", "remoteControl/status/changed", "warning",
    "thread/status/changed", "item/agentMessage/delta", "item/reasoning/textDelta",
    "item/reasoning/summaryTextDelta", "item/reasoning/summaryPartAdded",
})


def _tokens(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _usage(params: dict[str, Any]) -> Usage:
    value = params.get("tokenUsage")
    total = value.get("total") if isinstance(value, dict) else None
    if not isinstance(total, dict):
        raise protocol.ProtocolError("Invalid native cumulative usage")
    return Usage(
        input_tokens=_tokens(total.get("inputTokens")),
        output_tokens=_tokens(total.get("outputTokens")),
        cached_input_tokens=_tokens(total.get("cachedInputTokens")),
    )


def _safe_item(item: object) -> dict[str, Any]:
    if not isinstance(item, dict) or item.get("type") not in {
        "userMessage", "agentMessage", "reasoning",
    }:
        raise protocol.ProtocolError("Native execution item is unavailable")
    if item.get("type") == "agentMessage" and (
        item.get("questions") not in (None, []) or item.get("delivery") is not None
    ):
        raise protocol.ProtocolError("Native user questions and asynchronous delivery are unavailable")
    return item


async def _receive_turn(
    session: RestrictedCodexSession, thread_id: str, request_id: int,
) -> CompletionResponse:
    process = session.process
    if process is None:
        raise protocol.ProtocolError("Native process is unavailable")
    turn_id: str | None = None
    acknowledged = False
    usage = Usage()
    final_text: dict[str, str] = {}
    text_bytes = 0
    budget = protocol.FrameBudget(session.policy.max_turn_frames, session.policy.max_turn_bytes)
    while True:
        frame = await protocol.read(process, session.policy, budget=budget)
        if "id" in frame:
            if acknowledged or type(frame["id"]) is not int or frame["id"] != request_id:
                raise protocol.ProtocolError("Unexpected turn acknowledgement")
            result = frame.get("result")
            turn = result.get("turn") if isinstance(result, dict) else None
            if "error" in frame or not isinstance(turn, dict) or not isinstance(turn.get("id"), str):
                raise protocol.ProtocolError("Invalid turn acknowledgement")
            if turn_id is not None and turn_id != turn["id"]:
                raise protocol.ProtocolError("Turn identity changed")
            turn_id, acknowledged = turn["id"], True
            continue
        method, params = frame.get("method"), frame.get("params")
        if not isinstance(method, str) or not isinstance(params, dict):
            raise protocol.ProtocolError("Invalid native notification")
        turn_bound = method in {
            "turn/started", "turn/completed", "item/started", "item/completed",
            "thread/tokenUsage/updated", "item/agentMessage/delta",
            "item/reasoning/textDelta", "item/reasoning/summaryTextDelta",
            "item/reasoning/summaryPartAdded",
        }
        if (turn_bound and params.get("threadId") != thread_id) or (
            "threadId" in params and params["threadId"] != thread_id
        ):
            raise protocol.ProtocolError("Native thread identity changed")
        if method == "turn/started":
            turn = params.get("turn")
            candidate = turn.get("id") if isinstance(turn, dict) else None
            if not isinstance(candidate, str) or not candidate or (turn_id is not None and turn_id != candidate):
                raise protocol.ProtocolError("Invalid turn identity")
            turn_id = candidate
            continue
        if "turnId" in params and (turn_id is None or params["turnId"] != turn_id):
            raise protocol.ProtocolError("Native turn identity changed")
        if turn_bound and method not in ("turn/started", "turn/completed") and (
            turn_id is None or params.get("turnId") != turn_id
        ):
            raise protocol.ProtocolError("Native turn identity is unavailable")
        if method == "thread/tokenUsage/updated":
            if params.get("threadId") != thread_id or params.get("turnId") != turn_id:
                raise protocol.ProtocolError("Usage identity is unavailable")
            # A fresh thread's total includes native continuation/retry inference.
            usage = _usage(params)
        elif method in ("item/started", "item/completed"):
            item = _safe_item(params.get("item"))
            if method == "item/completed" and item["type"] == "agentMessage" and (
                item.get("phase") in (None, "final_answer")
            ):
                if not isinstance(item.get("text"), str) or not isinstance(item.get("id"), str):
                    raise protocol.ProtocolError("Invalid assistant message")
                text_bytes += len(item["text"].encode()) - len(final_text.get(item["id"], "").encode())
                final_text[item["id"]] = item["text"]
                if text_bytes > session.policy.max_frame_bytes:
                    raise protocol.ProtocolError("Assistant response exceeded frame budget")
        elif method == "turn/completed":
            turn = params.get("turn")
            if not acknowledged or not isinstance(turn, dict) or turn.get("id") != turn_id or (
                turn.get("status") != "completed" or turn.get("error") is not None
            ):
                raise protocol.ProtocolError("Native turn did not complete successfully")
            items = turn.get("items", [])
            if not isinstance(items, list):
                raise protocol.ProtocolError("Invalid terminal native items")
            for item in items:
                _safe_item(item)
            if not final_text:
                raise protocol.ProtocolError("Native turn has no final assistant message")
            return CompletionResponse(
                message=Message(role="assistant", content="\n".join(final_text.values())),
                usage=usage, provider_model=None, request_id=turn_id, finish_reason="stop",
            )
        elif method not in _PASSIVE_EVENTS:
            raise protocol.ProtocolError("Unexpected native execution notification")


class CodexLocalAdapter:
    """One submission; native inference continuation is bounded by the deadline."""

    def __init__(
        self, profile: CodexLocalProfile, *,
        policy: protocol.CodexProbePolicy = protocol.DEFAULT_CODEX_PROBE_POLICY,
        completion_timeout_seconds: float = 180.0,
    ) -> None:
        if isinstance(completion_timeout_seconds, bool) or not math.isfinite(
            completion_timeout_seconds
        ) or completion_timeout_seconds <= 0:
            raise ValueError("completion_timeout_seconds must be positive and finite")
        self.profile, self.policy = profile, policy
        self.completion_timeout_seconds = completion_timeout_seconds

    async def complete(
        self, request: CompletionRequest, credentials: Credentials | None,
    ) -> CompletionResponse:
        if request.provider != "openai" or request.connection_mode != "local":
            raise InvalidRequestError("Codex local adapter requires openai/local")
        if credentials is not None and (credentials.api_key or credentials.base_url):
            raise InvalidRequestError("Codex local authentication belongs to the dedicated provider profile")
        if request.tools or request.temperature is not None or request.max_output_tokens is not None:
            raise InvalidRequestError("Codex local requires tool-free provider-managed output")
        if request.session is not None:
            raise InvalidRequestError("Codex local replays the supplied transcript in a fresh ephemeral thread")
        session = RestrictedCodexSession(self.profile, self.policy)
        submitted = False
        cancelled = False

        async def perform() -> CompletionResponse:
            nonlocal submitted
            await asyncio.wait_for(session.open(), self.policy.total_seconds)
            thread = await asyncio.wait_for(
                session.start_thread(request.model, system_prompt(request)), self.policy.total_seconds,
            )
            if session.process is None:
                raise protocol.ProtocolError("Native process is unavailable")
            request_id = self.policy.max_model_pages + 4
            # Writing even partial turn/start bytes may begin billable inference.
            submitted = True
            await protocol.send(session.process, {"id": request_id, "method": "turn/start", "params": {
                "threadId": thread, "environments": [],
                "input": [{"type": "text", "text": transcript_prompt(request)}],
            }})
            response = await _receive_turn(session, thread, request_id)
            return response.model_copy(update={"runtime_facts": completion_runtime_facts(
                self, cli_name="codex-cli", cli_version=session.cli_version,
            )})

        try:
            return await asyncio.wait_for(perform(), self.completion_timeout_seconds)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as error:
            if submitted:
                raise ProviderCleanupError("Codex ended without a confirmed successful result") from error
            if isinstance(error, GTAProviderError):
                raise
            raise UnavailableError("Codex failed before request submission") from error
        finally:
            if not await session.close() and not cancelled:
                raise ProviderCleanupError("Codex native process cleanup was not confirmed")

    async def close(self) -> None:
        pass
