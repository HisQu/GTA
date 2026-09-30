"""Exact-version restricted native Gemini completion and readiness."""

from .adapter import GeminiLocalAdapter
from .probe import probe_gemini_capability
from .profile import GeminiLocalProfile
from .protocol import GeminiProbePolicy

__all__ = ["GeminiLocalAdapter", "GeminiLocalProfile", "GeminiProbePolicy", "probe_gemini_capability"]
