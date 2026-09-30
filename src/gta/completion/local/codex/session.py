"""A fresh restricted native session shared by capability probe and completion."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import tempfile
from pathlib import Path

from ...errors import AuthenticationError, InvalidRequestError
from .. import process as native_process
from ..probe import AuthMode, AuthState, LocalCliModel
from . import protocol
from .probe import _auth, _models
from .profile import (
    CodexLocalProfile,
    child_environment,
    native_executable,
    restricted_arguments,
    thread_parameters,
    validate_profile,
    validated_thread,
    verify_native,
)


class RestrictedCodexSession:
    def __init__(self, profile: CodexLocalProfile, policy: protocol.CodexProbePolicy) -> None:
        self.profile = profile
        self.policy = policy
        self.process: asyncio.subprocess.Process | None = None
        self.root: Path | None = None
        self.models: tuple[LocalCliModel, ...] = ()
        self.auth_state: AuthState = "unknown"
        self.auth_mode: AuthMode = "unknown"
        self.cli_version: str | None = None
        self.launch_pending = False
        self.aborted = False

    def _launch_cleanup(self, cleaned: bool) -> None:
        self.launch_pending = not cleaned
        if cleaned and self.aborted and self.process is None:
            self._remove_root()

    def _remove_root(self) -> bool:
        if self.root is not None:
            try:
                shutil.rmtree(self.root)
            except OSError:
                return False
            self.root = None
        return True

    @property
    def workspace(self) -> Path:
        if self.root is None:
            raise protocol.ProtocolError("Native session has not started")
        return self.root / "workspace"

    async def open(self) -> None:
        home = validate_profile(self.profile)
        executable = native_executable(self.profile)
        self.root = Path(tempfile.mkdtemp(prefix="gta-codex-"))
        env = child_environment(home, self.root)
        self.launch_pending = True
        self.cli_version = await verify_native(executable, env, self.workspace, self.policy.cli, self._launch_cleanup)
        self.launch_pending = True
        self.process = await native_process.launch(
            str(executable), *restricted_arguments(), env=env, cwd=self.workspace,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, limit=self.policy.max_frame_bytes + 1,
            creationflags=subprocess.CREATE_NO_WINDOW,
            seconds=self.policy.total_seconds, shutdown_seconds=self.policy.shutdown_seconds,
            cleanup_callback=self._launch_cleanup,
        )
        self.launch_pending = False
        await protocol.request(self.process, 1, "initialize", {
            "clientInfo": {"name": "gta_local", "title": "GTA local", "version": "1"},
            "capabilities": {"experimentalApi": True},
        }, self.policy)
        await protocol.send(self.process, {"method": "initialized"})
        self.auth_state, self.auth_mode = _auth(await protocol.request(
            self.process, 2, "account/read", {"refreshToken": False}, self.policy,
        ))
        if self.auth_state != "signed_in" or self.auth_mode != "subscription":
            raise AuthenticationError("Dedicated Codex profile requires ChatGPT subscription sign-in")
        self.models = await _models(self.process, self.policy)
        if not self.models:
            raise InvalidRequestError("Codex model catalogue is unavailable")

    async def start_thread(self, model: str, instructions: str = "") -> str:
        if model not in {entry.id for entry in self.models}:
            raise InvalidRequestError("Model was not advertised by the dedicated Codex profile")
        if self.process is None:
            raise protocol.ProtocolError("Native session has not started")
        result = await protocol.request(
            self.process, self.policy.max_model_pages + 3, "thread/start",
            thread_parameters(model, self.workspace, instructions), self.policy,
        )
        return validated_thread(result, model, self.workspace)

    async def close(self) -> bool:
        self.aborted = True
        if self.launch_pending:
            return False
        cleaned = self.process is None or await native_process.close(
            self.process, self.policy.shutdown_seconds,
        )
        return cleaned and self._remove_root()
