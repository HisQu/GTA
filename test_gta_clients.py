"""
Unit tests for GTA ChatAPI and AssistantAPI clients.
===================================================

Prerequisites
-------------
Provide valid `OPENAI_API_KEY` and/or `GOOGLE_API_KEY` *once*, using **any** of the following:

1. Two package-local `.env` files:

   - `ChatAPI/.env`
   - `AssistantAPI/.env`

2. **OR** a single project-level `.env` (repository root).
   Make sure you call `load_dotenv()` *before* importing the clients, or set the keys in your shell.

3. **OR** export the keys directly in your environment (e.g. `export OPENAI_API_KEY=...`).

Running the suite performs **real API calls** — costs may apply.
*Successful execution of these tests also serves as a basic check that the
configured API keys are valid for the tested operations and that the
respective API services are reachable.*

Test overview
-------------

+--------------------------------------+---------------------------------------+
| Test case                            | What it verifies                      |
+======================================+=======================================+
| *TestChatAPIClient*                  | Stateless chat & short-term memory    |
|                                      | for multiple ChatAPI models.          |
|                                      |                                       |
| - `test_openai_*`                    | OpenAI models                         |
| - `test_gemini_*`                    | Gemini models                         |
+--------------------------------------+---------------------------------------+
| *TestAssistantAPIClient*             | Full life-cycle: create → interact →  |
|                                      | memory → delete/reset for each        |
|                                      | provider.                             |
+--------------------------------------+---------------------------------------+
"""

import sys
import unittest
import uuid
from typing import Optional
from dotenv import load_dotenv

from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup: ensure package imports work when running file directly and load env
# ---------------------------------------------------------------------------
current_dir = Path(__file__).resolve().parent
central_env_path = current_dir / ".env" # Erwartet .env im selben Verzeichnis wie test_gta_clients.py

if central_env_path.exists():
    load_dotenv(dotenv_path=central_env_path, override=True) # override=True ist nützlich, falls Variablen schon in der Shell gesetzt sind
    print(f"Zentrale .env-Datei geladen von: {central_env_path}")
else:
    print(f"WARNUNG: Zentrale .env-Datei nicht gefunden unter {central_env_path}. "
          "Tests greifen auf Shell-Umgebungsvariablen oder client-spezifische .env-Dateien zurück (falls vorhanden).")



sys.path.insert(0, str(current_dir))

from ChatAPI.chat_api import ChatAPIClient  # noqa: E402
from AssistantAPI.assistant_api import AssistantAPIClient  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OPENAI_CHAT_MODELS = ["gpt-4o", "o3-mini"]
GEMINI_CHAT_MODELS = ["gemeni-2.5-flash", "gemeni-2.5-pro"]

OPENAI_ASSISTANT_MODEL = "gpt-4o"
GEMINI_ASSISTANT_MODEL = "gemeni-2.5-pro"

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

class _ChatMixin:
    """Reusable helpers for ChatAPI tests."""

    async def _expect_capital_of_france(self, client: ChatAPIClient) -> None:
        response = await client.send_message(
            "What is the capital of France? Respond with only the city name."
        )
        self.assertEqual(response.strip().lower(), "paris")

    async def _roundtrip_memory(self, client: ChatAPIClient, secret: str, ack: str) -> None:
        """Store *secret* then confirm retrieval."""
        confirm = await client.send_message(
            f"My secret code is '{secret}'. Respond only with '{ack}'"
        )
        self.assertEqual(confirm.strip().lower().rstrip('.'), ack.lower())

        retrieved = await client.send_message("What is my secret code? Respond only with the code.")
        self.assertEqual(retrieved.strip().lower().rstrip('.'), secret.lower())

# ---------------------------------------------------------------------------
# Chat API tests
# ---------------------------------------------------------------------------

class TestChatAPIClient(_ChatMixin, unittest.IsolatedAsyncioTestCase):
    """Verify basic chat responses and short-term memory."""

    # OpenAI models ---------------------------------------------------------

    async def test_openai_gpt4o_basic(self):
        """`gpt-4o` returns the capital of France."""
        await self._expect_capital_of_france(ChatAPIClient(model=OPENAI_CHAT_MODELS[0]))

    async def test_openai_o3mini_basic(self):
        """`o3-mini` returns the capital of France."""
        await self._expect_capital_of_france(ChatAPIClient(model=OPENAI_CHAT_MODELS[1]))

    async def test_openai_gpt4o_memory(self):
        """`gpt-4o` recalls a stored secret."""
        await self._roundtrip_memory(ChatAPIClient(model=OPENAI_CHAT_MODELS[0]), "skyfall", "code stored")

    async def test_openai_o3mini_memory(self):
        """`o3-mini` recalls a stored secret."""
        await self._roundtrip_memory(ChatAPIClient(model=OPENAI_CHAT_MODELS[1]), "cascade", "affirmative")

    # Gemini models --------------------------------------------------------

    async def test_gemini_flash_basic(self):
        """`gemeni-2.5-flash` returns the capital of France."""
        await self._expect_capital_of_france(ChatAPIClient(model=GEMINI_CHAT_MODELS[0]))

    async def test_gemini_pro_basic(self):
        """`gemeni-2.5-pro` returns the capital of France."""
        await self._expect_capital_of_france(ChatAPIClient(model=GEMINI_CHAT_MODELS[1]))

    async def test_gemini_flash_memory(self):
        """`gemeni-2.5-flash` recalls a stored secret."""
        await self._roundtrip_memory(ChatAPIClient(model=GEMINI_CHAT_MODELS[0]), "sunrise", "got it")

    async def test_gemini_pro_memory(self):
        """`gemeni-2.5-pro` recalls a stored secret."""
        await self._roundtrip_memory(ChatAPIClient(model=GEMINI_CHAT_MODELS[1]), "moonbeam", "acknowledged")

# ---------------------------------------------------------------------------
# Assistant API tests
# ---------------------------------------------------------------------------

class TestAssistantAPIClient(unittest.IsolatedAsyncioTestCase):
    """Full assistant life-cycle for OpenAI and Gemini implementations."""

    async def test_openai_assistant_lifecycle(self):
        """Create → interact → memory → delete flow on OpenAI."""
        client = AssistantAPIClient(model_name_for_creation=OPENAI_ASSISTANT_MODEL)
        await client.initialize()

        secret = "42"
        assistant_id: Optional[str] = None

        try:
            assis, thread = await client.create_assistant(
                name=f"Test OpenAI {uuid.uuid4().hex[:8]}",
                instructions=(
                    f"You are helpful. My secret number is {secret}. "
                    "If I ask, reply only with the number."
                ),
                model=OPENAI_ASSISTANT_MODEL,
            )
            assistant_id = assis.id

            await self._assistant_flow(
                client,
                thread.id,
                ready="Ready",
                secret_prompt="What is my secret number?",
                secret_expected=secret,
            )
        finally:
            if assistant_id:
                client.impl.assistant_id = assistant_id
                self.assertTrue(await client.delete_assistant())

    async def test_gemini_assistant_lifecycle(self):
        """Equivalent flow for Gemini configuration (reset instead of delete)."""
        client = AssistantAPIClient(model_name_for_creation=GEMINI_ASSISTANT_MODEL)
        await client.initialize()

        secret = "mango"
        try:
            cfg, thread_id = await client.create_assistant(
                name=f"Test Gemini {uuid.uuid4().hex[:8]}",
                instructions=(
                    f"You are helpful. My secret fruit is '{secret}'. "
                    "If I ask, reply only with the fruit."
                ),
                model=GEMINI_ASSISTANT_MODEL,
            )
            await self._assistant_flow(
                client,
                thread_id,
                ready="All set",
                secret_prompt="What is my secret fruit?",
                secret_expected=secret,
            )
        finally:
            self.assertTrue(await client.delete_assistant())

    # Helper ---------------------------------------------------------------

    async def _assistant_flow(
        self,
        client: AssistantAPIClient,
        thread_id: str,
        *,
        ready: str,
        secret_prompt: str,
        secret_expected: str,
    ) -> None:
        """Reusable two-step conversation check (greet + memory)."""
        # Greet
        run = await client.submit_message_to_assistant(
            f"Hello! Confirm you are ready by responding with '{ready}'.",
            thread_id=thread_id,
        )
        await client.wait_on_run(run, thread_id)
        latest = client.get_latest_message_content(
            await client.get_response_messages(thread_id=thread_id)
        )[0]
        self.assertIn(ready.lower(), latest.lower())

        # Memory
        run = await client.submit_message_to_assistant(secret_prompt, thread_id=thread_id)
        await client.wait_on_run(run, thread_id)
        latest = client.get_latest_message_content(
            await client.get_response_messages(thread_id=thread_id)
        )[0]
        self.assertEqual(latest.strip().lower(), secret_expected.lower())


if __name__ == "__main__":
    unittest.main()
