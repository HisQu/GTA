"""Fresh restricted ACP process, shared by Gemini readiness and completion."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path

from ...errors import InvalidRequestError
from .. import process as native_process
from ..json_rpc import ProtocolError
from ..probe import LocalCliModel
from . import protocol
from .profile import (
    VERIFIED_GEMINI_VERSION,
    GeminiLocalProfile,
    ProfileLease,
    child_environment,
    verify_bundle,
)


class RestrictedGeminiSession:
    def __init__(self, profile: GeminiLocalProfile, policy: protocol.GeminiProbePolicy) -> None:
        self.profile, self.policy = profile, policy
        self.process: asyncio.subprocess.Process | None = None
        self.root: Path | None = None
        self.lease: ProfileLease | None = None
        self.models: tuple[LocalCliModel, ...] = ()
        self.cli_version: str | None = None
        self.session_id: str | None = None
        self.launch_pending = False
        self.aborted = False

    def _release_resources(self) -> bool:
        if self.lease is not None and not self.lease.release():
            return False
        if self.root is not None:
            try:
                shutil.rmtree(self.root)
            except OSError:
                return False
            self.root = None
        return True

    def _launch_cleanup(self, cleaned: bool) -> None:
        self.launch_pending = not cleaned
        if cleaned and self.aborted and self.process is None:
            self._release_resources()

    async def open(self, model: str | None = None, max_tokens: int | None = None,
                   temperature: float | None = None) -> None:
        self.lease = ProfileLease(self.profile)
        verify_bundle(self.profile)
        self.lease.acquire()
        self.lease.configure(model, max_tokens, temperature)
        self.root = Path(tempfile.mkdtemp(prefix="gta-gemini-"))
        env = child_environment(self.lease.home, self.root)
        env["PATH"] = str(self.profile.node_executable.parent) + ";" + str(Path(env.get("SYSTEMROOT", "C:/Windows")) / "System32")
        args = [str(self.profile.cli_bundle), "--acp", "-e", "none"]
        if model is not None:
            args.extend(("--model", model))
        self.launch_pending = True
        self.process = await native_process.launch(
            str(self.profile.node_executable), *args, env=env, cwd=self.root / "workspace",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, limit=self.policy.max_frame_bytes + 1,
            creationflags=native_process.hidden_creationflags(), seconds=self.policy.total_seconds,
            shutdown_seconds=self.policy.shutdown_seconds, cleanup_callback=self._launch_cleanup,
        )
        self.launch_pending = False
        initialized = await protocol.request(self.process, 1, "initialize", {
            "protocolVersion": 1, "clientCapabilities": {},
            "clientInfo": {"name": "gta_local", "version": "1"},
        }, self.policy)
        info = initialized.get("agentInfo")
        if initialized.get("protocolVersion") != 1 or not isinstance(info, dict) or (
            info.get("name") != "gemini-cli" or info.get("version") != VERIFIED_GEMINI_VERSION
        ):
            raise ProtocolError("Gemini runtime version is unverified")
        self.cli_version = info["version"]
        created = await protocol.request(self.process, 2, "session/new", {
            "cwd": str(self.root / "workspace"), "mcpServers": [],
        }, self.policy)
        identity, models = created.get("sessionId"), created.get("models")
        if not isinstance(identity, str) or not identity or not isinstance(models, dict):
            raise ProtocolError("Gemini session identity is unavailable")
        self.session_id = identity
        entries = models.get("availableModels")
        if not isinstance(entries, list):
            raise ProtocolError("Gemini model catalogue is unavailable")
        available = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("modelId"), str):
                raise ProtocolError("Invalid Gemini model catalogue")
            name = entry["modelId"]
            if name and name not in {"auto", "pro", "flash", "flash-lite"} and not name.startswith("auto-"):
                label = entry.get("name")
                available.append(LocalCliModel(name, label if isinstance(label, str) else name))
        self.models = tuple(available)
        if not self.models:
            raise ProtocolError("Gemini concrete model catalogue is unavailable")
        if model is not None:
            if model not in {entry.id for entry in self.models}:
                raise InvalidRequestError("Model was not advertised by the dedicated Gemini profile")
            if models.get("currentModelId") != model:
                raise ProtocolError("Gemini selected model changed")
            await protocol.request(self.process, 3, "session/set_model", {
                "sessionId": identity, "modelId": model,
            }, self.policy, identity)

    async def cancel(self) -> None:
        if self.process is not None and self.session_id is not None:
            from ..json_rpc import send

            try:
                await asyncio.wait_for(send(self.process, {"jsonrpc": "2.0", "method": "session/cancel",
                    "params": {"sessionId": self.session_id}}), self.policy.shutdown_seconds)
            except (OSError, asyncio.TimeoutError, ProtocolError):
                pass

    async def close(self) -> bool:
        self.aborted = True
        if self.launch_pending:
            return False
        cleaned = self.process is None or await native_process.close(self.process, self.policy.shutdown_seconds)
        return cleaned and self._release_resources()
