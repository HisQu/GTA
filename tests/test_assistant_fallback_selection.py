import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

try:
    import dotenv  # type: ignore[unused-import]
except ImportError:
    dotenv_stub = types.ModuleType("dotenv")
    dotenv_stub.load_dotenv = lambda *args, **kwargs: None
    sys.modules["dotenv"] = dotenv_stub

from gta.AssistantAPI.assistant_api import AssistantAPIClient  # noqa: E402


class _CaptureGeminiImpl:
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
        self.pro_model_name = pro_model_name
        self.flash_model_name = flash_model_name
        self.max_retries = max_retries
        self.retry_max_wait = retry_max_wait
        self.thread_id = None


class TestAssistantFallbackSelection(unittest.TestCase):
    def test_pro_model_uses_rolling_latest_flash_fallback(self) -> None:
        with (
            patch.dict(os.environ, {"GOOGLE_API_KEY": "test-google-key"}, clear=False),
            patch("gta.AssistantAPI.assistant_api.GeminiAssistantImplementation", _CaptureGeminiImpl),
        ):
            client = AssistantAPIClient(model_name_for_creation="gemini-2.5-pro")

        self.assertEqual(client.impl.pro_model_name, "models/gemini-2.5-pro")  # type: ignore[attr-defined]
        self.assertEqual(client.impl.flash_model_name, "models/gemini-flash-latest")  # type: ignore[attr-defined]


if __name__ == "__main__":
    unittest.main()
