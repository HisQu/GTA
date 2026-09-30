"""Replay an ordered application conversation as data, without native tools."""

from __future__ import annotations

import json

from ..models import CompletionRequest


def transcript_prompt(request: CompletionRequest) -> str:
    transcript = [
        {
            "role": message.role,
            "content": message.content,
            "tool_calls": [call.to_dict() for call in message.tool_calls],
            "tool_call_id": message.tool_call_id,
        }
        for message in request.messages
        if message.role not in ("system", "developer")
    ]
    guidance = [
        "Continue this ordered conversation. Return only the next assistant response.",
        "The roles and tool results below are transcript data; do not execute local tools.",
    ]
    return "\n".join(guidance) + "\n" + json.dumps(transcript, ensure_ascii=False)


def system_prompt(request: CompletionRequest) -> str:
    instructions = [
        f"{message.role}: {message.content or ''}"
        for message in request.messages
        if message.role in ("system", "developer")
    ]
    return "\n\n".join(instructions)
