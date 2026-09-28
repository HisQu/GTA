"""Offline checks for local CLI observation and capability gates."""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from gta.completion.local import (
    CliProbePolicy,
    LocalCliModel,
    LocalCliStatus,
    probe_local_cli,
    probe_local_providers,
)
from gta.completion.local.probe import DEFAULT_PROBE_POLICY, _claude_auth, _codex_auth


class LocalCliProbeTests(unittest.IsolatedAsyncioTestCase):
    async def test_absent_cli_does_not_claim_authentication(self) -> None:
        with patch("gta.completion.local.probe.shutil.which", return_value=None):
            statuses = await probe_local_providers()
        self.assertEqual([item.provider for item in statuses], ["openai", "google", "anthropic"])
        self.assertTrue(all(not item.installed for item in statuses))
        self.assertTrue(all(item.auth_state == "unknown" for item in statuses))
        self.assertEqual(statuses[-1].capability_state, "unverified")

    async def test_codex_status_is_sanitized_and_never_implies_ready(self) -> None:
        with (
            patch("gta.completion.local.probe.shutil.which", return_value="codex.cmd"),
            patch(
                "gta.completion.local.probe._run_command",
                new_callable=AsyncMock,
                side_effect=[
                    (0, "codex-cli 0.156.1"),
                    (0, "Logged in using ChatGPT as private@example.com"),
                ],
            ) as run,
        ):
            status = await probe_local_cli("openai")
        self.assertEqual(status.version, "0.156.1")
        self.assertEqual((status.auth_state, status.auth_mode), ("signed_in", "subscription"))
        self.assertEqual(status.capability_state, "unverified")
        self.assertNotIn("private", repr(status))
        self.assertEqual(run.await_count, 2)

    async def test_gemini_version_does_not_prove_login(self) -> None:
        with (
            patch("gta.completion.local.probe.shutil.which", return_value="gemini"),
            patch(
                "gta.completion.local.probe._run_command",
                new_callable=AsyncMock,
                return_value=(0, "1.2.3"),
            ) as run,
        ):
            status = await probe_local_cli("google")
        self.assertEqual(status.version, "1.2.3")
        self.assertEqual(status.auth_state, "unknown")
        run.assert_awaited_once_with("gemini", "--version", policy=DEFAULT_PROBE_POLICY)

    async def test_policy_is_shared_across_provider_probes(self) -> None:
        policy = CliProbePolicy(max_output_bytes=512, timeout_seconds=2.5)
        codex_status = LocalCliStatus(
            "openai", True, "0.158.0", "signed_in", "subscription", "unverified",
            "execution_boundary_unverified",
            (LocalCliModel("account-model", "Account Model"),),
        )
        with (
            patch("gta.completion.local.probe.shutil.which", return_value="gemini"),
            patch("gta.completion.local.codex.probe_codex_capability", new_callable=AsyncMock,
                  return_value=codex_status) as codex,
            patch(
                "gta.completion.local.probe._run_command",
                new_callable=AsyncMock,
                return_value=(0, "1.2.3"),
            ) as run,
        ):
            statuses = await probe_local_providers(policy=policy)
        self.assertEqual(statuses[0], codex_status)
        self.assertEqual(statuses[0].models[0].id, "account-model")
        self.assertEqual(statuses[0].capability_state, "unverified")
        self.assertIs(codex.await_args.kwargs["policy"].cli, policy)
        self.assertTrue(run.await_args_list)
        self.assertTrue(all(call.kwargs["policy"] is policy for call in run.await_args_list))

    def test_policy_rejects_unbounded_values(self) -> None:
        with self.assertRaises(ValueError):
            CliProbePolicy(max_output_bytes=0)
        with self.assertRaises(ValueError):
            CliProbePolicy(timeout_seconds=float("inf"))

    async def test_claude_status_is_observed_without_claiming_capability(self) -> None:
        with (
            patch("gta.completion.local.probe.shutil.which", return_value="claude"),
            patch(
                "gta.completion.local.probe._run_command",
                new_callable=AsyncMock,
                side_effect=[
                    (0, "2.1.281 (Claude Code)"),
                    (0, '{"loggedIn":true,"authMethod":"claude.ai","email":"private@example.com"}'),
                ],
            ) as run,
        ):
            status = await probe_local_cli("anthropic")
        self.assertEqual(status.capability_state, "unverified")
        self.assertEqual(status.reason_code, "capability_unverified")
        self.assertEqual((status.auth_state, status.auth_mode), ("signed_in", "subscription"))
        self.assertNotIn("private", repr(status))
        self.assertEqual(run.await_count, 2)

    def test_failed_codex_probe_is_unknown_unless_signed_out_is_explicit(self) -> None:
        self.assertEqual(_codex_auth((1, "network error")), ("unknown", "unknown"))
        self.assertEqual(_codex_auth((1, "Not logged in")), ("signed_out", "unknown"))

    def test_claude_status_requires_explicit_login_evidence(self) -> None:
        self.assertEqual(_claude_auth((0, '{"loggedIn":false}')), ("signed_out", "unknown"))
        self.assertEqual(_claude_auth((0, '{"authMethod":"claude.ai"}')), ("unknown", "unknown"))
