import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

from dotenv import load_dotenv

from gta.model_definitions import (
    resolve_model_api,
    OPENAI_API_KEY_ENV,
    GOOGLE_API_KEY_ENV,
)
from gta.ChatAPI.openai_chat_impl import OpenAIChatImplementation
from gta.ChatAPI.gemini_chat_impl import GeminiChatImplementation

# ---------------------------------------------------------------------------
# Logging -------------------------------------------------------------------
# ---------------------------------------------------------------------------
LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(
        LOG_DIR, datetime.now(timezone.utc).strftime("chat_api_%Y%m%dT%H%M%SZ.log")
    ),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Client --------------------------------------------------------------------
# ---------------------------------------------------------------------------
class ChatAPIClient:
    """High-level chat wrapper choosing OpenAI or Gemini behind the scenes."""

    def __init__(self, model: str, prompt: str = "") -> None:
        load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
        self.model_name, self.api_type = resolve_model_api(model)
        self.prompt = prompt

        if self.api_type == "openai":
            key = os.getenv(OPENAI_API_KEY_ENV)
            if not key:
                raise EnvironmentError(f"{OPENAI_API_KEY_ENV} not set")
            self.impl: OpenAIChatImplementation | GeminiChatImplementation = OpenAIChatImplementation(
                api_key=key, model_name=self.model_name, prompt=prompt
            )
        else:
            key = os.getenv(GOOGLE_API_KEY_ENV)
            if not key:
                raise EnvironmentError(f"{GOOGLE_API_KEY_ENV} not set")
            self.impl = GeminiChatImplementation(
                api_key=key, model_name=self.model_name, prompt=prompt
            )

    # ------------------------------------------------------------------
    # Messaging ---------------------------------------------------------
    # ------------------------------------------------------------------
    async def send_message(self, text: str) -> str:
        """Send *text* using the configured backend."""
        return await self.impl.send_message(text)

    async def send_payload(self, system_prompt: str, user_message: str) -> str:
        return await self.impl.send_payload(system_prompt, user_message)

    # ------------------------------------------------------------------
    # History -----------------------------------------------------------
    # ------------------------------------------------------------------
    def get_conversation_history(self) -> list[dict[str, Any]]:
        return self.impl.get_conversation_history()

    def pretty_print_conversation(self) -> None:
        self.impl.pretty_print_conversation()

    # ------------------------------------------------------------------
    # Persistence -------------------------------------------------------
    # ------------------------------------------------------------------
    def _default_path(self) -> str:
        base = os.path.join(os.path.dirname(__file__), "conversations", "chat")
        os.makedirs(base, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return os.path.join(base, f"conversation_{ts}.json")

    def save_conversation_to_file(self, path: Optional[str] = None) -> None:
        path = path or self._default_path()
        self.impl.save_conversation_to_file(path)
        logger.info("Conversation saved to %s", path)


# ---------------------------------------------------------------------------
# Demo ----------------------------------------------------------------------
# ---------------------------------------------------------------------------
async def _demo() -> None:
    client = ChatAPIClient("gpt-4o", prompt="You are concise.")
    print(await client.send_message("Who invented Python?"))
    client.pretty_print_conversation()
    client.save_conversation_to_file()


if __name__ == "__main__":
    asyncio.run(_demo())
