"""Transient, authenticated Responses cursors; the full transcript stays authoritative."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from typing import Any, Literal

from pydantic import Field, ValidationError

from ..models import CompletionRequest, ContractModel, Message, SessionState
from ..service import Credentials


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _prefix(messages: tuple[Message, ...]) -> str:
    return _digest([message.to_dict() for message in messages])


def _context(request: CompletionRequest) -> str:
    return _digest(request.model_dump(mode="json", exclude={"messages", "session"}))


class ResponseCursor(ContractModel):
    kind: Literal["openai_response"] = "openai_response"
    response_id: str = Field(min_length=1, max_length=200)
    prefix_length: int = Field(gt=0)
    prefix_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    context_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    token: str = Field(pattern=r"^[0-9a-f]{64}$")


class OpenAISessions:
    """One adapter's credential-bound issuer, without a cursor registry or key export."""

    def __init__(self) -> None:
        self._credentials: Credentials | None = None
        self._key = secrets.token_bytes(32)

    def clear(self) -> None:
        self._credentials = None
        self._key = secrets.token_bytes(32)

    def _bind(self, credentials: Credentials | None) -> None:
        if credentials != self._credentials:
            self.clear()
            self._credentials = credentials

    def _token(self, facts: dict[str, Any]) -> str:
        payload = json.dumps(facts, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return hmac.new(self._key, payload, hashlib.sha256).hexdigest()

    def continuation(self, request: CompletionRequest, credentials: Credentials | None) -> ResponseCursor | None:
        self._bind(credentials)
        if request.session_context is None or request.session is None or request.session.version != 1:
            return None
        try:
            cursor = ResponseCursor.model_validate(request.session.data)
        except ValidationError:
            return None
        facts = cursor.model_dump(exclude={"token"})
        if not hmac.compare_digest(cursor.token, self._token(facts)) or (
            cursor.prefix_length >= len(request.messages)
            or cursor.context_sha256 != _context(request)
            or cursor.prefix_sha256 != _prefix(request.messages[:cursor.prefix_length])
        ):
            return None
        return cursor

    def issue(self, request: CompletionRequest, message: Message, response_id: str,
              credentials: Credentials | None) -> SessionState:
        self._bind(credentials)
        facts = {
            "kind": "openai_response", "response_id": response_id,
            "prefix_length": len(request.messages) + 1,
            "prefix_sha256": _prefix((*request.messages, message)),
            "context_sha256": _context(request),
        }
        cursor = ResponseCursor.model_validate(facts | {"token": self._token(facts)})
        return SessionState(version=1, provider=request.provider, model=request.model,
                            connection_mode=request.connection_mode, data=cursor.to_dict())
