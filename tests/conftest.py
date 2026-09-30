"""Offline by default; legacy live-provider tests require explicit opt-in."""

import os

import pytest
import pytest_socket

from tests.support.codex_profile import codex_profile as codex_profile

LIVE = os.environ.get("GTA_LIVE_TESTS") == "1"
collect_ignore = [] if LIVE else ["test_gta_clients.py"]


def pytest_configure():
    if not LIVE:
        os.environ["PYTHON_DOTENV_DISABLED"] = "1"
        for name in (
            "OPENAI_API_KEY",
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
            "KISSKI_API_KEY",
            "OPENAI_API_KEY_KISSKI",
            "ANTHROPIC_API_KEY",
        ):
            os.environ.pop(name, None)
        # Windows asyncio creates its internal socketpair over loopback.
        pytest_socket.socket_allow_hosts(["127.0.0.1", "::1"])


@pytest.fixture(autouse=True)
def offline_network():
    if not LIVE:
        pytest_socket.socket_allow_hosts(["127.0.0.1", "::1"])
