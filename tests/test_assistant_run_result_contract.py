import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from unittest.mock import AsyncMock, MagicMock, patch


project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

# gta/__init__.py imports ChatAPI which imports dotenv.
# Keep this test self-contained even if optional deps are missing.
try:
    import dotenv  # type: ignore[unused-import]
except ImportError:
    dotenv_stub = types.ModuleType("dotenv")
    dotenv_stub.load_dotenv = lambda *args, **kwargs: None
    sys.modules["dotenv"] = dotenv_stub

from gta.AssistantAPI.assistant_api import AssistantAPIClient  # noqa: E402
from gta.AssistantAPI.codex_assistant_impl import CodexAssistantImplementation  # noqa: E402
from gta.AssistantAPI.run_result import RunResult  # noqa: E402


class _FakeOpenAIImpl:
    def __init__(
        self,
        api_key: str,
        assistant_id: str | None = None,
        max_retries: int = 3,
        retry_max_wait: float = 60.0,
    ):
        self.api_key = api_key
        self.assistant_id = assistant_id
        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait
        self.thread_id = None

    async def submit_message_to_assistant(self, text: str, thread_id: str | None = None) -> RunResult:
        return RunResult(
            id="openai-run-1",
            status="in_progress",
            model="gpt-4o",
            usage={"total_tokens": 42},
            output=[{"type": "message"}],
        )

    async def wait_on_run(self, run_obj: RunResult, thread_id_obj: str | None = None) -> RunResult:
        return RunResult(id=run_obj.id, status="completed", model=run_obj.model)


class _FakeGeminiImpl:
    def __init__(
        self,
        api_key: str,
        model_name: str,
        assistant_id: str | None = None,
        pro_model_name: str | None = None,
        flash_model_name: str | None = None,
        max_retries: int = 3,
        retry_max_wait: float = 60.0,
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.assistant_id = assistant_id
        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait
        self.thread_id = None

    async def submit_message_to_assistant(self, text: str, thread_id: str | None = None) -> RunResult:
        return RunResult(id="gemini-run-1", status="completed", model=self.model_name)

    async def wait_on_run(self, run_obj: RunResult, thread_id: str | None = None) -> RunResult:
        return run_obj


class TestAssistantRunResultContract(unittest.IsolatedAsyncioTestCase):
    async def test_wait_for_run_completion_returns_same_type_for_both_providers(self) -> None:
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-openai", "GOOGLE_API_KEY": "test-gemini"}, clear=False),
            patch("gta.AssistantAPI.assistant_api.OpenAIAssistantImplementation", _FakeOpenAIImpl),
            patch("gta.AssistantAPI.assistant_api.GeminiAssistantImplementation", _FakeGeminiImpl),
        ):
            clients = [
                AssistantAPIClient(model_name_for_creation="gpt-4o"),
                AssistantAPIClient(model_name_for_creation="gemini-2.5-flash"),
            ]

            for client in clients:
                client.thread_id = "thread-1"
                run_id = await client.start_run("hello")
                completed_run = await client.wait_for_run_completion()

                self.assertIsInstance(run_id, str)
                self.assertIsInstance(completed_run, RunResult)
                self.assertEqual("completed", completed_run.status)
                self.assertTrue(hasattr(completed_run, "id"))
                self.assertTrue(hasattr(completed_run, "status"))
                self.assertEqual(completed_run.status, completed_run.get("status"))
            
            AssistantAPIClient(model_name_for_creation="Harness-GPT-6.1-Sol")

            with patch.object(
                CodexAssistantImplementation,
                "_send",
                AsyncMock(return_value="hello from codex"),
                ):
                run_id = await client.start_run("hello")
                result = await client.wait_for_run_completion()

class TestRunResultDictCompatibility(unittest.TestCase):
    def test_missing_dict_key_raises_keyerror(self) -> None:
        run = RunResult(id="run-1", status="completed")
        with self.assertRaises(KeyError):
            _ = run["missing_key"]


if __name__ == "__main__":
    unittest.main()
