"""Offline Claude Agent SDK checks; no model request is made."""

from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

from claude_agent_sdk import AssistantMessage, ResultMessage, SystemMessage, TextBlock

from gta.completion import CompletionRequest, Message
from gta.completion.errors import (
    InvalidRequestError,
    ProviderCleanupError,
    UnavailableError,
)
from gta.completion.local import (
    ClaudeLocalAdapter,
    LocalCliStatus,
    probe_claude_capability,
)


def request(**changes: object) -> CompletionRequest:
    base = CompletionRequest(
        provider="anthropic", model="claude-test-model", connection_mode="local",
        messages=(Message(role="user", content="Describe a small data model"),),
        max_output_tokens=1024,
    )
    return base.model_copy(update=changes)


def status() -> LocalCliStatus:
    return LocalCliStatus(
        "anthropic", True, "2.1.281", "signed_in", "subscription",
        "unverified", "capability_unverified",
    )


class FakeClient:
    def __init__(self, options, messages=(), models=None):
        self.options = options
        self.messages = messages
        self.models = models if models is not None else [
            {"value": "claude-test-model", "displayName": "Test model"}
        ]
        self.sent = None
        self.closed = False

    async def connect(self):
        pass

    async def get_server_info(self):
        return {"models": self.models}

    async def query(self, prompt):
        self.sent = prompt

    async def receive_response(self):
        for message in self.messages:
            yield message

    async def disconnect(self):
        self.closed = True


class ClaudeLocalAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_capability_probe_reads_models_without_prompt(self) -> None:
        clients = []

        def factory(options):
            client = FakeClient(options)
            clients.append(client)
            return client

        with (
            patch("gta.completion.local.claude.probe_local_cli", new_callable=AsyncMock, return_value=status()),
            patch("gta.completion.local.claude.shutil.which", return_value="claude.exe"),
            patch("claude_agent_sdk.ClaudeSDKClient", side_effect=factory),
        ):
            observed = await probe_claude_capability()
        self.assertEqual(observed.capability_state, "ready")
        self.assertEqual(observed.models[0].id, "claude-test-model")
        self.assertEqual(observed.models[0].label, "Test model")
        self.assertIsNone(clients[0].sent)
        self.assertTrue(clients[0].closed)

    async def test_completion_accepts_empty_roster_and_reports_usage(self) -> None:
        clients = []

        def factory(options):
            client = FakeClient(options, messages=(
            SystemMessage("init", {"tools": [], "mcp_servers": []}),
            AssistantMessage([TextBlock("Model drafted")], "served-model"),
            ResultMessage(
                subtype="success", duration_ms=1, duration_api_ms=1,
                is_error=False, num_turns=1, session_id="session-private",
                result="Model drafted", usage={
                    "input_tokens": 12, "output_tokens": 4, "cache_read_input_tokens": 3,
                },
            ),
            ))
            clients.append(client)
            return client
        with (
            patch("gta.completion.local.claude.probe_local_cli", new_callable=AsyncMock, return_value=status()) as probe,
            patch("gta.completion.local.claude.shutil.which", return_value="claude.exe"),
            patch("claude_agent_sdk.ClaudeSDKClient", side_effect=factory),
        ):
            response = await ClaudeLocalAdapter().complete(request(), None)
        client = clients[0]
        options = client.options
        self.assertEqual(options.cli_path, "claude.exe")
        self.assertEqual(options.tools, [])
        self.assertEqual(options.disallowed_tools, ["*"])
        self.assertEqual(options.setting_sources, [])
        self.assertTrue(options.strict_mcp_config)
        self.assertEqual(options.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "1024")
        self.assertIn("Describe a small data model", client.sent)
        self.assertEqual(response.message.content, "Model drafted")
        self.assertEqual(response.provider_model, "served-model")
        self.assertEqual(response.runtime_facts.cli_name, "claude")
        self.assertEqual(response.runtime_facts.cli_version, status().version)
        self.assertEqual(response.runtime_facts.sdk_name, "claude-agent-sdk")
        probe.assert_awaited_once()
        self.assertEqual(response.usage.input_tokens, 12)
        self.assertEqual(response.usage.cached_input_tokens, 3)
        self.assertIsNone(response.session)
        self.assertTrue(client.closed)

    async def test_nonempty_roster_rejects_result(self) -> None:
        client = FakeClient(None, messages=(
            SystemMessage("init", {"tools": ["Bash"], "mcp_servers": []}),
        ))
        with (
            patch("gta.completion.local.claude.probe_local_cli", new_callable=AsyncMock, return_value=status()),
            patch("gta.completion.local.claude.shutil.which", return_value="claude.exe"),
            patch("claude_agent_sdk.ClaudeSDKClient", return_value=client),
        ):
            with self.assertRaises(ProviderCleanupError):
                await ClaudeLocalAdapter().complete(request(), None)
        self.assertTrue(client.closed)

    async def test_missing_terminal_result_is_not_retryable(self) -> None:
        client = FakeClient(None, messages=(SystemMessage("init", {"tools": [], "mcp_servers": []}),))
        with (
            patch("gta.completion.local.claude.probe_local_cli", new_callable=AsyncMock, return_value=status()),
            patch("gta.completion.local.claude.shutil.which", return_value="claude.exe"),
            patch("claude_agent_sdk.ClaudeSDKClient", return_value=client),
        ):
            with self.assertRaises(ProviderCleanupError):
                await ClaudeLocalAdapter().complete(request(), None)

    async def test_ambient_api_key_prevents_sdk_launch(self) -> None:
        with (
            patch("gta.completion.local.claude.probe_local_cli", new_callable=AsyncMock, return_value=status()),
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "dummy"}),
            patch("claude_agent_sdk.ClaudeSDKClient") as launch,
        ):
            with self.assertRaises(InvalidRequestError):
                await ClaudeLocalAdapter().complete(request(), None)
        launch.assert_not_called()

    async def test_unsupported_temperature_fails_before_launch(self) -> None:
        with self.assertRaises(InvalidRequestError):
            await ClaudeLocalAdapter().complete(request(temperature=0.5), None)

    async def test_cancellation_disconnects_without_a_result(self) -> None:
        waiting = asyncio.Event()

        class HangingClient(FakeClient):
            async def receive_response(self):
                waiting.set()
                await asyncio.Event().wait()
                yield None

        client = HangingClient(None)
        with (
            patch("gta.completion.local.claude.probe_local_cli", new_callable=AsyncMock, return_value=status()),
            patch("gta.completion.local.claude.shutil.which", return_value="claude.exe"),
            patch("claude_agent_sdk.ClaudeSDKClient", return_value=client),
        ):
            task = asyncio.create_task(ClaudeLocalAdapter().complete(request(), None))
            await asyncio.wait_for(waiting.wait(), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(client.closed)

    async def test_system_instructions_use_sdk_system_prompt(self) -> None:
        clients = []

        def factory(options):
            client = FakeClient(options, messages=(
                SystemMessage("init", {"tools": [], "mcp_servers": []}),
                ResultMessage(
                    subtype="success", duration_ms=1, duration_api_ms=1,
                    is_error=False, num_turns=1, session_id="private",
                    result="OK", usage={"input_tokens": 1, "output_tokens": 1},
                ),
            ))
            clients.append(client)
            return client

        messages = (
            Message(role="system", content="System instruction"),
            Message(role="user", content="User question"),
            Message(role="developer", content="Developer instruction"),
        )
        with (
            patch("gta.completion.local.claude.probe_local_cli", new_callable=AsyncMock, return_value=status()),
            patch("gta.completion.local.claude.shutil.which", return_value="claude.exe"),
            patch("claude_agent_sdk.ClaudeSDKClient", side_effect=factory),
        ):
            await ClaudeLocalAdapter().complete(request(messages=messages), None)
        client = clients[0]
        self.assertIn("System instruction", client.options.system_prompt)
        self.assertIn("Developer instruction", client.options.system_prompt)
        self.assertNotIn("System instruction", client.sent)
        self.assertNotIn("Developer instruction", client.sent)
        self.assertIn("User question", client.sent)

    async def test_probe_read_deadline_cleans_client_without_prompt(self) -> None:
        class HangingRead(FakeClient):
            async def get_server_info(self):
                await asyncio.Event().wait()

        client = HangingRead(None)
        with (
            patch("gta.completion.local.claude.probe_local_cli", new_callable=AsyncMock, return_value=status()),
            patch("gta.completion.local.claude.shutil.which", return_value="claude.exe"),
            patch("claude_agent_sdk.ClaudeSDKClient", return_value=client),
        ):
            observed = await asyncio.wait_for(probe_claude_capability(init_timeout_seconds=0.01), 1)
        self.assertEqual(observed.capability_state, "unverified")
        self.assertEqual(observed.reason_code, "capability_probe_failed")
        self.assertTrue(client.closed)
        self.assertIsNone(client.sent)

    async def test_completion_model_info_deadline_is_before_submission(self) -> None:
        class HangingRead(FakeClient):
            async def get_server_info(self):
                await asyncio.Event().wait()
        client = HangingRead(None)
        with (
            patch("gta.completion.local.claude.probe_local_cli", new_callable=AsyncMock, return_value=status()),
            patch("gta.completion.local.claude.shutil.which", return_value="claude.exe"),
            patch("claude_agent_sdk.ClaudeSDKClient", return_value=client),
        ):
            with self.assertRaises(UnavailableError):
                await asyncio.wait_for(ClaudeLocalAdapter(init_timeout_seconds=0.01).complete(request(), None), 1)
        self.assertTrue(client.closed)
        self.assertIsNone(client.sent)

    async def test_cleanup_deadline_cannot_grant_readiness_or_leak_task(self) -> None:
        cancelled = asyncio.Event()
        class HangingClose(FakeClient):
            async def disconnect(self):
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        client = HangingClose(None)
        tasks = asyncio.all_tasks()
        with (
            patch("gta.completion.local.claude.probe_local_cli", new_callable=AsyncMock, return_value=status()),
            patch("gta.completion.local.claude.shutil.which", return_value="claude.exe"),
            patch("claude_agent_sdk.ClaudeSDKClient", return_value=client),
        ):
            observed = await asyncio.wait_for(probe_claude_capability(cleanup_timeout_seconds=0.01), 1)
        self.assertEqual(observed.capability_state, "unverified")
        self.assertEqual(observed.reason_code, "capability_cleanup_failed")
        self.assertEqual(observed.models, ())
        self.assertTrue(cancelled.is_set())
        self.assertEqual(asyncio.all_tasks(), tasks)

    async def test_completion_cleanup_timeout_is_not_a_confirmed_success(self) -> None:
        class HangingClose(FakeClient):
            async def disconnect(self):
                await asyncio.Event().wait()
        client = HangingClose(None, messages=(
            SystemMessage("init", {"tools": [], "mcp_servers": []}),
            ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1,
                          is_error=False, num_turns=1, session_id="private", result="OK"),
        ))
        with (
            patch("gta.completion.local.claude.probe_local_cli", new_callable=AsyncMock, return_value=status()),
            patch("gta.completion.local.claude.shutil.which", return_value="claude.exe"),
            patch("claude_agent_sdk.ClaudeSDKClient", return_value=client),
        ):
            with self.assertRaises(ProviderCleanupError):
                await asyncio.wait_for(ClaudeLocalAdapter(cleanup_timeout_seconds=0.01).complete(request(), None), 1)

    def test_timeout_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            ClaudeLocalAdapter(init_timeout_seconds=0)
        with self.assertRaises(ValueError):
            ClaudeLocalAdapter(cleanup_timeout_seconds=0)
