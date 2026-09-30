"""Canonical routing to implemented restricted local transports."""

from __future__ import annotations

from ..errors import InvalidRequestError, UnavailableError
from .claude import ClaudeLocalAdapter
from .codex import CodexLocalAdapter, CodexLocalProfile


def local_completion_adapter(
    provider: str, *, codex_profile: CodexLocalProfile | None = None,
) -> ClaudeLocalAdapter | CodexLocalAdapter:
    if provider == "anthropic":
        return ClaudeLocalAdapter()
    if provider == "openai":
        if codex_profile is None:
            raise InvalidRequestError("A dedicated Codex local profile must be configured")
        return CodexLocalAdapter(codex_profile)
    raise UnavailableError("This local provider has no verified completion transport")
