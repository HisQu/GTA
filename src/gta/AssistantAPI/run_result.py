from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(slots=True)
class RunResult:
    """Provider-neutral run representation for AssistantAPI."""

    id: str
    status: str
    model: Optional[str] = None
    usage: Optional[Any] = None
    output: Optional[Any] = None
    metadata: Optional[dict[str, Any]] = None

    def __getitem__(self, key: str) -> Any:
        """Backward-compatible dict-style access (e.g. run["status"])."""
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key) from None

    def get(self, key: str, default: Any = None) -> Any:
        """
        Dict-like compatibility accessor.
        Allows legacy code paths that previously used Gemini dicts:
        run.get("status"), run.get("id"), etc.
        """
        return getattr(self, key, default)
