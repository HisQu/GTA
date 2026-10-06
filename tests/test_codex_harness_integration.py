import os
import shutil
import unittest

from gta.AssistantAPI.assistant_api import AssistantAPIClient
from gta.AssistantAPI.run_result import RunResult


def find_codex_harness_command() -> str | None:
    """
    Find a real Codex-Harness installation.

    Priority:
    1. GTA_CODEX_COMMAND environment variable
    2. codex-harness available on PATH
    """

    configured = os.environ.get("GTA_CODEX_COMMAND")

    if configured:
        return configured

    executable = shutil.which("codex-harness")

    if executable:
        return executable

    return None


class TestCodexHarnessIntegration(
    unittest.IsolatedAsyncioTestCase
    ):
    async def asyncSetUp(self) -> None:
        command = find_codex_harness_command()

        if not command:
            self.skipTest(
                "codex-harness is not available. "
                "Install Codex-Harness or set GTA_CODEX_COMMAND."
            )

        # AssistantAPIClient reads this variable itself.
        os.environ["GTA_CODEX_COMMAND"] = command

        self.client = AssistantAPIClient(
            model_name_for_creation="Harness-GPT-5.6-Terra",
            max_retries=1,
            retry_max_wait=1.0,
        )

    async def asyncTearDown(self) -> None:
        if hasattr(self, "client"):
            await self.client.cleanup_client(
                keep_conversations=True
            )

    async def test_real_codex_harness_roundtrip(self) -> None:
        """
        Full integration test:

        GTA
        -> CodexAssistantImplementation
        -> codex-harness
        -> Codex
        -> GTA
        """

        await self.client.init_assistant(
            name="Codex Harness Integration Test",
            instructions=(
                "You are running an automated integration test. "
                "Answer the user's request exactly and concisely."
            ),
        )

        self.assertIsNotNone(
            self.client.assistant_id
        )

        self.assertIsNotNone(
            self.client.thread_id
        )

        run_id = await self.client.start_run(
            "Reply with exactly: CODEX_HARNESS_OK"
        )

        self.assertIsInstance(
            run_id,
            str,
        )

        self.assertTrue(
            run_id,
        )

        run = await self.client.wait_for_run_completion()

        self.assertIsInstance(
            run,
            RunResult,
        )

        self.assertEqual(
            run.status,
            "completed",
        )

        response = await self.client.get_latest_response()

        self.assertIsNotNone(
            response
        )

        self.assertEqual(
            response.strip(),
            "CODEX_HARNESS_OK",
        )


    async def test_real_codex_harness_keeps_assistant_prompt(
        self,
    ) -> None:
        """
        Verify that the system/assistant prompt is actually passed
        through Codex-Harness.
        """

        await self.client.init_assistant(
            name="Codex Prompt Integration Test",
            instructions=(
                "Whenever the user asks for the test word, "
                "reply with exactly: BANANE"
            ),
        )

        await self.client.start_run(
            "Give me the test word."
        )

        run = await self.client.wait_for_run_completion()

        self.assertEqual(
            run.status,
            "completed",
        )

        response = await self.client.get_latest_response()

        self.assertIsNotNone(
            response
        )

        self.assertEqual(
            response.strip(),
            "BANANE",
        )


if __name__ == "__main__":
    unittest.main()