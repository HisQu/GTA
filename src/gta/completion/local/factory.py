"""Canonical routing to implemented restricted local transports."""

from __future__ import annotations

from ..errors import InvalidRequestError, UnavailableError
from .claude import ClaudeLocalAdapter
from .codex import CodexLocalAdapter, CodexLocalProfile
from .gemini import GeminiLocalAdapter, GeminiLocalProfile


def local_completion_adapter(
    provider: str, *, codex_profile: CodexLocalProfile | None = None,
    gemini_profile: GeminiLocalProfile | None = None,
) -> ClaudeLocalAdapter | CodexLocalAdapter | GeminiLocalAdapter:
    if provider == "anthropic":
        return ClaudeLocalAdapter()
    if provider == "openai":
        if codex_profile is None:
            raise InvalidRequestError("A dedicated Codex local profile must be configured")
        return CodexLocalAdapter(codex_profile)
    if provider == "google":
        if gemini_profile is None:
            raise InvalidRequestError("A dedicated Gemini local profile must be configured")
        return GeminiLocalAdapter(gemini_profile)
    raise UnavailableError("This local provider has no verified completion transport")
