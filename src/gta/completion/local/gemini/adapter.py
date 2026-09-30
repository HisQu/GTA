"""One tool-free Gemini ACP completion with provider-owned local authentication."""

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
from ..json_rpc import FrameBudget, ProtocolError, read_frame, send
from ..transcript import system_prompt, transcript_prompt
from .profile import GeminiLocalProfile
from .protocol import DEFAULT_GEMINI_PROBE_POLICY, GeminiProbePolicy, session_update
from .session import RestrictedGeminiSession


def completion_text(request: CompletionRequest) -> str:
    """A fixed leading envelope keeps slash, shell and file syntax as transcript data."""
    return "GTA completion instructions and ordered transcript follow.\n" + system_prompt(request) + "\n" + transcript_prompt(request)


def _usage(result: dict[str, Any], model: str) -> Usage:
    meta = result.get("_meta")
    quota = meta.get("quota") if isinstance(meta, dict) else None
    if not isinstance(quota, dict):
        return Usage()
    model_usage = quota.get("model_usage")
    if isinstance(model_usage, list) and any(
        not isinstance(entry, dict) or entry.get("model") != model for entry in model_usage
    ):
        raise ProtocolError("Gemini native model selection changed")
    count = quota.get("token_count")
    value = count.get("input_tokens") if isinstance(count, dict) else None
    # ACP reports candidatesTokenCount without thoughtsTokenCount. The portable
    # output field must remain unknown instead of implying full inference usage.
    return Usage(input_tokens=value if type(value) is int and value >= 0 else None)


async def _receive_completion(session: RestrictedGeminiSession, model: str) -> CompletionResponse:
    if session.process is None or session.session_id is None:
        raise ProtocolError("Gemini process is unavailable")
    budget = FrameBudget(session.policy.max_turn_frames, session.policy.max_turn_bytes)
    text: list[str] = []
    text_bytes = 0
    while True:
        frame = await read_frame(session.process, session.policy.max_frame_bytes, budget=budget)
        if frame.get("jsonrpc") != "2.0":
            raise ProtocolError("Invalid Gemini JSON-RPC version")
        if "id" in frame:
            if type(frame["id"]) is not int or frame["id"] != 4 or "error" in frame:
                raise ProtocolError("Gemini did not confirm successful completion")
            result = frame.get("result")
            if not isinstance(result, dict) or result.get("stopReason") != "end_turn" or not text:
                raise ProtocolError("Gemini did not complete an assistant response")
            return CompletionResponse(message=Message(role="assistant", content="".join(text)),
                usage=_usage(result, model), provider_model=None,
                request_id=session.session_id, finish_reason="stop")
        update = session_update(frame, session.session_id)
        kind = update.get("sessionUpdate")
        if kind in {"agent_message_chunk", "agent_thought_chunk"}:
            content = update.get("content")
            if not isinstance(content, dict) or content.get("type") != "text" or not isinstance(content.get("text"), str):
                raise ProtocolError("Unexpected Gemini output content")
            if kind == "agent_message_chunk":
                text_bytes += len(content["text"].encode())
                if text_bytes > session.policy.max_turn_bytes:
                    raise ProtocolError("Gemini assistant response exceeded stream budget")
                text.append(content["text"])
        elif kind not in {"available_commands_update", "session_info_update"}:
            raise ProtocolError("Unexpected Gemini execution or model-change event")


class GeminiLocalAdapter:
    def __init__(self, profile: GeminiLocalProfile, *, policy: GeminiProbePolicy = DEFAULT_GEMINI_PROBE_POLICY,
                 completion_timeout_seconds: float = 180.0) -> None:
        if isinstance(completion_timeout_seconds, bool) or not math.isfinite(completion_timeout_seconds) or completion_timeout_seconds <= 0:
            raise ValueError("completion_timeout_seconds must be positive and finite")
        self.profile, self.policy = profile, policy
        self.completion_timeout_seconds = completion_timeout_seconds
        self._sessions: set[RestrictedGeminiSession] = set()

    async def complete(self, request: CompletionRequest, credentials: Credentials | None) -> CompletionResponse:
        if request.provider != "google" or request.connection_mode != "local":
            raise InvalidRequestError("Gemini local adapter requires google/local")
        if credentials is not None and (credentials.api_key or credentials.base_url):
            raise InvalidRequestError("Gemini authentication belongs to the dedicated provider profile")
        if request.tools or request.session is not None:
            raise InvalidRequestError("Gemini local requires a tool-free fresh transcript")
        session = RestrictedGeminiSession(self.profile, self.policy)
        self._sessions.add(session)
        submitted = False
        cancelled = False

        async def perform() -> CompletionResponse:
            nonlocal submitted
            await asyncio.wait_for(session.open(request.model, request.max_output_tokens, request.temperature), self.policy.total_seconds)
            if session.process is None:
                raise ProtocolError("Gemini process is unavailable")
            submitted = True
            await send(session.process, {"jsonrpc": "2.0", "id": 4, "method": "session/prompt", "params": {
                "sessionId": session.session_id, "prompt": [{"type": "text", "text": completion_text(request)}],
            }})
            response = await _receive_completion(session, request.model)
            return response.model_copy(update={"runtime_facts": completion_runtime_facts(
                self, cli_name="gemini-cli", cli_version=session.cli_version,
            )})

        try:
            return await asyncio.wait_for(perform(), self.completion_timeout_seconds)
        except asyncio.CancelledError:
            cancelled = True
            if submitted:
                await session.cancel()
            raise
        except Exception as error:
            if submitted:
                await session.cancel()
                raise ProviderCleanupError("Gemini ended without a confirmed successful result") from error
            if isinstance(error, GTAProviderError):
                raise
            raise UnavailableError("Gemini failed before request submission") from error
        finally:
            if await session.close():
                self._sessions.discard(session)
            elif not cancelled:
                raise ProviderCleanupError("Gemini native process cleanup was not confirmed")

    async def close(self) -> None:
        for session in tuple(self._sessions):
            if await session.close():
                self._sessions.discard(session)
        if self._sessions:
            raise ProviderCleanupError("Gemini native process cleanup was not confirmed")
