import asyncio
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

from dotenv import load_dotenv

from gta.model_definitions import (
    resolve_model_api,
    OPENAI_API_KEY_ENV,
    GOOGLE_API_KEY_ENV,
    get_kisski_api_key,
    get_kisski_base_url,
    get_kisski_chat_completion_params,
    get_kisski_timeout_seconds,
)
from gta.ChatAPI.openai_chat_impl import OpenAIChatImplementation
from gta.ChatAPI.gemini_chat_impl import GeminiChatImplementation
from gta.ChatAPI.codex_chat_impl import CodexChatImplementation

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class ChatAPIClient:
    """High-level chat wrapper choosing OpenAI or Gemini behind the scenes.

    IMPORTANT:
    This client owns network resources (HTTP connections) via the underlying SDK clients.
    Call `await close()` (or use `async with`) to close transports deterministically.
    This is especially important under unittest.IsolatedAsyncioTestCase (Windows/Proactor),
    where event loops are closed after each test.
    """

    def __init__(
        self,
        model: str,
        prompt: str = "",
        *,
        max_retries: int = 5,
        retry_max_wait: float = 60.0,
    ) -> None:
        """
        Parameters
        ----------
        max_retries:
            Maximum total number of attempts (initial attempt + retries) for
            transient API errors (503, 429, connection errors).
            E.g. ``5`` means 1 initial call and up to 4 automatic retries.
        retry_max_wait:
            Maximum seconds to wait between consecutive retry attempts.
        """
        load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

        self.model_name, self.api_type = resolve_model_api(model)
        self.prompt = prompt

        self._closed = False

        if self.api_type == "openai":
            key = os.getenv(OPENAI_API_KEY_ENV)
            if not key:
                raise EnvironmentError(f"{OPENAI_API_KEY_ENV} not set")
            self.impl: OpenAIChatImplementation | GeminiChatImplementation | CodexChatImplementation = OpenAIChatImplementation(
                api_key=key,
                model_name=self.model_name,
                prompt=prompt,
                max_retries=max_retries,
                retry_max_wait=retry_max_wait,
                auto_close=False,
                provider_name="OpenAI",
            )
        elif self.api_type == "google":
            key = os.getenv(GOOGLE_API_KEY_ENV)
            if not key:
                raise EnvironmentError(f"{GOOGLE_API_KEY_ENV} not set")
            self.impl = GeminiChatImplementation(
                api_key=key,
                model_name=self.model_name,
                prompt=prompt,
                max_retries=max_retries,
                retry_max_wait=retry_max_wait,
            )
        elif self.api_type == "kisski":
            key = get_kisski_api_key()
            if not key:
                raise EnvironmentError("KISSKI_API_KEY not set")
            self.impl = OpenAIChatImplementation(
                api_key=key,
                model_name=self.model_name,
                prompt=prompt,
                base_url=get_kisski_base_url(),
                timeout=get_kisski_timeout_seconds(),
                client_max_retries=0,
                max_retries=max_retries,
                retry_max_wait=retry_max_wait,
                auto_close=False,
                completion_params=get_kisski_chat_completion_params(self.model_name),
                provider_name="KISSKI",
            )
        elif self.api_type == "codex-cli":
            codex_cmd = os.getenv("GTA_CODEX_COMMAND")
            if not codex_cmd:
                raise EnvironmentError("GTA_CODEX_COMMAND not set")

            self.impl = CodexChatImplementation(
                command=codex_cmd.split(),
                model_name=self.model_name,
                prompt=prompt,
                max_retries=max_retries,
                retry_max_wait=retry_max_wait,
            )
        else:
            raise ValueError(f"Unsupported API type '{self.api_type}' for model '{self.model_name}'.")

    # ------------------------------------------------------------------
    # Context manager (recommended)
    # ------------------------------------------------------------------
    async def __aenter__(self) -> "ChatAPIClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    async def aclose(self) -> None:
        """Alias for close() to match common async client naming."""
        await self.close()

    async def close(self) -> None:
        """Close underlying transport resources deterministically."""
        if self._closed:
            return
        self._closed = True

        impl = getattr(self, "impl", None)
        if impl is None:
            return

        # Prefer explicit async close patterns if present
        try:
            if hasattr(impl, "aclose") and callable(getattr(impl, "aclose")):
                await impl.aclose()
                return

            if hasattr(impl, "close") and callable(getattr(impl, "close")):
                res = impl.close()
                # close() might be sync or async depending on provider implementation
                if asyncio.iscoroutine(res):
                    await res
                return

        except Exception:
            logger.exception("Failed while closing ChatAPIClient implementation")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("ChatAPIClient is closed. Create a new instance or use it as an async context manager.")

    # ------------------------------------------------------------------
    # Messaging
    # ------------------------------------------------------------------
    async def send_message(self, text: str) -> str:
        """Send *text* using the configured backend."""
        self._ensure_open()
        return await self.impl.send_message(text)

    async def send_payload(self, system_prompt: str, user_message: str) -> str:
        self._ensure_open()
        return await self.impl.send_payload(system_prompt, user_message)

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------
    def get_conversation_history(self) -> list[dict[str, Any]]:
        return self.impl.get_conversation_history()

    def pretty_print_conversation(self) -> None:
        self.impl.pretty_print_conversation()

    # ------------------------------------------------------------------
    # Persistence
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
# Demo
# ---------------------------------------------------------------------------
async def _demo() -> None:
    async with ChatAPIClient("codex-harness", prompt="You are concise.") as client:
        print(await client.send_message("Who invented Python?"))
        client.pretty_print_conversation()
        client.save_conversation_to_file()


if __name__ == "__main__":
    asyncio.run(_demo())
