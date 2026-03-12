"""GTA - GPT and Gemini API clients for Digital Humanities projects."""

from gta.ChatAPI.chat_api import ChatAPIClient
from gta.AssistantAPI.assistant_api import AssistantAPIClient

__version__ = "0.2.2"
__all__ = ["ChatAPIClient", "AssistantAPIClient"]
