import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from gta.ChatAPI.chat_api import ChatAPIClient
from gta.ChatAPI.codex_chat_impl import CodexChatImplementation


class TestCodexChatFacade(unittest.TestCase):
    def test_chat_client_selects_codex_impl(self) -> None:
        client = ChatAPIClient(
            model="Harness-GPT-5.6-Terra",
            max_retries=4,
        )

        self.assertEqual(client.api_type, "codex-cli")
        self.assertEqual(client.model_name, "gpt-5.6-terra")
        self.assertIsInstance(
            client.impl,
            CodexChatImplementation,
        )
        self.assertEqual(
            client.impl.model_name,
            "gpt-5.6-terra",
        )
        self.assertEqual(
            client.impl.max_retries,
            4,
        )

        # Aktueller Default der Implementierung
        self.assertEqual(
            client.impl.retry_max_wait,
            60.0,
        )


class TestCodexChatImplementation(
    unittest.IsolatedAsyncioTestCase
    ):
    async def test_send_message_returns_output_from_success_response(
        self,
        ) -> None:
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

        mock_create_subprocess = AsyncMock(
            return_value=fake_process
        )

        with (
            patch.object(
                CodexChatImplementation,
                "_find_codex_cli",
                return_value="codex-harness",
            ),
            patch(
                "gta.ChatAPI.codex_chat_impl."
                "asyncio.create_subprocess_exec",
                mock_create_subprocess,
            ),
        ):
            impl = CodexChatImplementation(
                model_name="gpt-5.6-terra"
            )

            result = await impl.send_message(
                "Sag Hallo Welt"
            )

        self.assertEqual(
            result,
            "Hallo Welt",
        )

        fake_process.communicate.assert_awaited_once()

        stdin_payload = (
            fake_process.communicate
            .call_args
            .args[0]
            .decode("utf-8")
            .strip()
        )

        self.assertEqual(
            json.loads(stdin_payload),
            {
                "input": "Sag Hallo Welt",
                "config": {
                    "model": "gpt-5.6-terra",
                    "enabledTools": [],
                    "requestPrompt": "",
                },
            },
        )

    async def test_send_message_raises_on_error_response(
        self,
        ) -> None:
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

        with (
            patch.object(
                CodexChatImplementation,
                "_find_codex_cli",
                return_value="codex-harness",
            ),
            patch(
                "gta.ChatAPI.codex_chat_impl."
                "asyncio.create_subprocess_exec",
                AsyncMock(
                    return_value=fake_process
                ),
            ),
        ):
            impl = CodexChatImplementation(
                model_name="gpt-5.6-terra",
                prompt="cmd",
            )

            with self.assertRaises(
                RuntimeError
            ) as exc:
                await impl.send_message(
                    "Sag Hallo"
                )

        self.assertIn(
            "bad input",
            str(exc.exception),
        )

    async def test_send_message_raises_on_nonzero_exit_code(
        self,
    ) -> None:
        fake_process = MagicMock()
        fake_process.returncode = 1
        fake_process.communicate = AsyncMock(
            return_value=(
                b"",
                b"Codex process failed",
            )
        )

        with (
            patch.object(
                CodexChatImplementation,
                "_find_codex_cli",
                return_value="codex-harness",
            ),
            patch(
                "gta.ChatAPI.codex_chat_impl."
                "asyncio.create_subprocess_exec",
                AsyncMock(
                    return_value=fake_process
                ),
            ),
        ):
            impl = CodexChatImplementation(
                model_name="gpt-5.6-terra"
            )

            with self.assertRaises(
                RuntimeError
            ) as exc:
                await impl.send_message(
                    "Hallo"
                )

        self.assertIn(
            "Codex process failed",
            str(exc.exception),
        )

    async def test_send_message_raises_on_invalid_json(
        self,
    ) -> None:
        fake_process = MagicMock()
        fake_process.returncode = 0
        fake_process.communicate = AsyncMock(
            return_value=(
                b"not-json",
                b"",
            )
        )

        with (
            patch.object(
                CodexChatImplementation,
                "_find_codex_cli",
                return_value="codex-harness",
            ),
            patch(
                "gta.ChatAPI.codex_chat_impl."
                "asyncio.create_subprocess_exec",
                AsyncMock(
                    return_value=fake_process
                ),
            ),
        ):
            impl = CodexChatImplementation(
                model_name="gpt-5.6-terra"
            )

            with self.assertRaises(
                (RuntimeError, json.JSONDecodeError)
            ):
                await impl.send_message(
                    "Hallo"
                )

    async def test_send_message_uses_codex_harness_cli(
        self,
    ) -> None:
        fake_process = MagicMock()
        fake_process.returncode = 0
        fake_process.communicate = AsyncMock(
            return_value=(
                json.dumps(
                    {
                        "apiVersion": "1",
                        "status": "success",
                        "output": "OK",
                    }
                ).encode("utf-8"),
                b"",
            )
        )

        mock_create_subprocess = AsyncMock(
            return_value=fake_process
        )

        with (
            patch.object(
                CodexChatImplementation,
                "_find_codex_cli",
                return_value="codex-harness",
            ),
            patch(
                "gta.ChatAPI.codex_chat_impl."
                "asyncio.create_subprocess_exec",
                mock_create_subprocess,
            ),
        ):
            impl = CodexChatImplementation(
                model_name="gpt-5.6-terra"
            )

            await impl.send_message(
                "Hallo"
            )

        mock_create_subprocess.assert_awaited_once()

        args = (
            mock_create_subprocess
            .call_args
            .args
        )

        self.assertEqual(
            args[0],
            "codex-harness",
        )


if __name__ == "__main__":
    unittest.main()git 