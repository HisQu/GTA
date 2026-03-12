from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(slots=True)
class RunResult:
    """Provider-neutral run representation for AssistantAPI."""

    id: str
    status: str
    model: Optional[str] = None
