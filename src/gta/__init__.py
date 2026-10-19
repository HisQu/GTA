"""GTA - GPT and Gemini API clients for Digital Humanities projects."""

from gta.ChatAPI.chat_api import ChatAPIClient
from gta.AssistantAPI.assistant_api import AssistantAPIClient
from gta.capabilities import (
    ModelCapabilities,
    get_model_capabilities,
    get_static_model_capabilities,
    list_registered_model_capabilities,
    list_available_model_details,
    list_available_models,
)

__version__ = "0.4.0a1"
__all__ = [
    "ChatAPIClient",
    "AssistantAPIClient",
    "ModelCapabilities",
    "get_model_capabilities",
    "get_static_model_capabilities",
    "list_registered_model_capabilities",
    "list_available_model_details",
    "list_available_models",
]
