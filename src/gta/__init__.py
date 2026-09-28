"""GTA - GPT and Gemini API clients for Digital Humanities projects."""

from gta.ChatAPI.chat_api import ChatAPIClient
from gta.AssistantAPI.assistant_api import AssistantAPIClient
from gta.capabilities import (
    ModelCapabilities,
    RegisteredModelCapabilities,
    get_model_capabilities,
    list_registered_model_capabilities,
    list_available_models,
)

__version__ = "0.3.0"
__all__ = [
    "ChatAPIClient",
    "AssistantAPIClient",
    "ModelCapabilities",
    "RegisteredModelCapabilities",
    "get_model_capabilities",
    "list_registered_model_capabilities",
    "list_available_models",
]
