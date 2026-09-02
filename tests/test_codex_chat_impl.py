import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from dotenv import load_dotenv
from datetime import datetime, timezone

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from gta.ChatAPI.chat_api import ChatAPIClient  # noqa: E402
from gta.ChatAPI.codex_chat_impl import CodexChatImplementation  # noqa: E402

load_dotenv()

GTA_CODEX_COMMAND = os.getenv("GTA_CODEX_COMMAND")

# class TestCodexChatFacade(unittest.TestCase):
#     def test_chat_client_selects_codex_impl(self) -> None:
#         with patch.dict(os.environ, {"GTA_CODEX_COMMAND": "npx tsx src/adapters/cli.ts"}, clear=False):
#             client = ChatAPIClient(model="codex", max_retries=4, retry_max_wait=11.0)

#         self.assertEqual(client.api_type, "codex")
#         self.assertEqual(client.model_name, "codex-harness")
#         self.assertIsInstance(client.impl, CodexChatImplementation)
#         self.assertEqual(client.impl.model_name, "codex-harness")
#         self.assertEqual(client.impl.max_retries, 4)
#         self.assertEqual(client.impl.retry_max_wait, 11.0)
#         self.assertEqual(client.impl.command, ["npx", "tsx", "src/adapters/cli.ts"])

class TestCodexChatFacade(unittest.TestCase):
    def test_chat_client_selects_codex_impl(self) -> None:
        
        with patch.dict(os.environ, {"GTA_CODEX_COMMAND": GTA_CODEX_COMMAND}, clear=False):
            client = ChatAPIClient(model="codex-harness", max_retries=4, retry_max_wait=11.0)

        self.assertEqual(client.api_type, "codex-cli")
        self.assertEqual(client.model_name, "codex-harness")
        self.assertIsInstance(client.impl, CodexChatImplementation)
        self.assertEqual(client.impl.model_name, "codex-harness")
        self.assertEqual(client.impl.max_retries, 4)
        self.assertEqual(client.impl.retry_max_wait, 11.0)
        self.assertEqual(client.impl.command, ["npx", "tsx", "src/adapters/cli.ts"])


class TestCodexChatImplementation(unittest.IsolatedAsyncioTestCase):
    async def test_send_message_returns_output_from_success_response(self) -> None:
        fake_process = MagicMock()
        fake_process.returncode = 0
        fake_process.communicate = AsyncMock(
            return_value=(
                json.dumps(
                    {
                        "apiVersion": "1",
                        "status": "success",
                        "output": "Hallo Welt",
                    }
                ).encode("utf-8"),
                b"",
            )
        )

        with patch("gta.ChatAPI.codex_chat_impl.asyncio.create_subprocess_exec", AsyncMock(return_value=fake_process)):
            impl = CodexChatImplementation(command=["dummy", "cmd"])
            result = await impl.send_message("Sag Hallo")

        self.assertEqual(result, "Hallo Welt")
        fake_process.communicate.assert_awaited_once()
        stdin_payload = fake_process.communicate.call_args.args[0].decode("utf-8").strip()
        self.assertEqual(
            json.loads(stdin_payload),
            {
                "input": "Sag Hallo",
                "config": {"model": "codex", "requestPrompt": ""},
            },
        )

    async def test_send_message_raises_on_error_response(self) -> None:
        fake_process = MagicMock()
        fake_process.returncode = 0
        fake_process.communicate = AsyncMock(
            return_value=(
                json.dumps(
                    {
                        "apiVersion": "1",
                        "status": "error",
                        "error": {
                            "code": "INVALID_REQUEST",
                            "message": "bad input",
                            "retryable": False,
                        },
                    }
                ).encode("utf-8"),
                b"",
            )
        )

        with patch("gta.ChatAPI.codex_chat_impl.asyncio.create_subprocess_exec", AsyncMock(return_value=fake_process)):
            impl = CodexChatImplementation(command=["dummy", "cmd"])
            with self.assertRaises(RuntimeError) as exc:
                await impl.send_message("Sag Hallo")

        self.assertIn("INVALID_REQUEST", str(exc.exception))
        self.assertIn("bad input", str(exc.exception))


if __name__ == "__main__":
    unittest.main()
