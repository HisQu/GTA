"""API completion adapters; credentials and SDK clients are scoped to one call."""

from .anthropic_api import AnthropicAdapter
from .gemini_api import GeminiAdapter
from .openai_compatible import KISSKIAdapter
from .openai_responses import OpenAIAdapter

__all__ = ["AnthropicAdapter", "GeminiAdapter", "KISSKIAdapter", "OpenAIAdapter"]
