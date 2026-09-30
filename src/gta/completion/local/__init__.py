"""Local provider probes and restricted Claude Code completion."""

from .claude import ClaudeLocalAdapter, probe_claude_capability
from .codex import (
    CodexLocalAdapter,
    CodexLocalProfile,
    CodexProbePolicy,
    probe_codex_capability,
)
from .factory import local_completion_adapter
from .gemini import (
    GeminiLocalAdapter,
    GeminiLocalProfile,
    GeminiProbePolicy,
    probe_gemini_capability,
)
from .probe import (
    CliProbePolicy,
    LocalCliModel,
    LocalCliStatus,
    probe_local_cli,
    probe_local_providers,
)

__all__ = [
    "ClaudeLocalAdapter",
    "CliProbePolicy",
    "CodexLocalAdapter",
    "CodexLocalProfile",
    "CodexProbePolicy",
    "GeminiLocalAdapter",
    "GeminiLocalProfile",
    "GeminiProbePolicy",
    "LocalCliModel",
    "LocalCliStatus",
    "local_completion_adapter",
    "probe_claude_capability",
    "probe_codex_capability",
    "probe_gemini_capability",
    "probe_local_cli",
    "probe_local_providers",
]
