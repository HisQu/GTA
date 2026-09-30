"""Restricted native Gemini profile, opaque authentication and OS settings lease."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from ...errors import InvalidRequestError, UnavailableError

VERIFIED_GEMINI_VERSION = "0.62.0"
VERIFIED_BUNDLE_SHA256 = "7a94e8ee526483abfe67c93c88c94f7737fe0ab4a87c1df2ffba5347e7e9d49a"
_HELD_LEASES: set[ProfileLease] = set()


@dataclass(frozen=True, slots=True)
class GeminiLocalProfile:
    """Explicit native GEMINI_CLI_HOME and the official bundled CLI executable."""

    state_home: Path
    cli_bundle: Path
    node_executable: Path

    def __post_init__(self) -> None:
        if any(not isinstance(path, Path) for path in (
            self.state_home, self.cli_bundle, self.node_executable,
        )):
            raise TypeError("Gemini profile paths must be pathlib.Path values")
        if any(not path.is_absolute() for path in (
            self.state_home, self.cli_bundle, self.node_executable,
        )):
            raise InvalidRequestError("Gemini profile paths must be absolute")


def _aliased(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(path.stat(), "st_file_attributes", 0) & 0x400)


def validate_home(profile: GeminiLocalProfile) -> Path:
    if platform.system() != "Windows" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise UnavailableError("Restricted Gemini is verified on Windows x64 only")
    home = profile.state_home
    if not home.is_dir() or home.resolve() in {Path.home().resolve(), (Path.home() / ".gemini").resolve()}:
        raise InvalidRequestError("A dedicated existing Gemini CLI home is required")
    if any(_aliased(path) for path in (home, *home.parents)):
        raise InvalidRequestError("Gemini profile aliases are unavailable")
    return home.resolve()


def validate_profile(home: Path) -> None:
    """Inspect names/metadata only; authentication and session contents stay opaque."""
    count = 0
    for path in home.rglob("*"):
        count += 1
        if count > 10_000 or _aliased(path):
            raise InvalidRequestError("Gemini profile discovery could not be bounded")
        if path.name.casefold() in {"gemini.md", ".env", ".env.local", "local.env"}:
            raise InvalidRequestError("Gemini profile memory and environment files are unavailable")
        if path.is_dir() and path.name.casefold() in {
            "extensions", "skills", "agents", "commands", "hooks", "policies",
        } and any(path.iterdir()):
            raise InvalidRequestError("Gemini profile extensions are unavailable")


def bundle_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if _aliased(path):
            raise UnavailableError("Gemini native bundle aliases are unavailable")
        if path.is_file():
            content = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1_048_576), b""):
                    content.update(chunk)
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + content.hexdigest().encode() + b"\n")
    return digest.hexdigest()


def verify_bundle(profile: GeminiLocalProfile) -> None:
    bundle = profile.cli_bundle
    if not bundle.is_file() or _aliased(bundle) or bundle.name != "gemini.js" or bundle.parent.name != "bundle":
        raise UnavailableError("Gemini official bundled executable is unavailable")
    if not profile.node_executable.is_file() or _aliased(profile.node_executable):
        raise UnavailableError("Node executable is unavailable")
    metadata_path = bundle.parent.parent / "package.json"
    try:
        if _aliased(metadata_path) or metadata_path.stat().st_size > 16_384:
            raise ValueError("Invalid package metadata")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("name") != "@google/gemini-cli" or (
            metadata.get("version") != VERIFIED_GEMINI_VERSION
        ) or metadata.get("bin") != {"gemini": "bundle/gemini.js"}:
            raise ValueError("Unverified package")
        if bundle_digest(bundle.parent) != VERIFIED_BUNDLE_SHA256:
            raise ValueError("Unverified bundle")
    except (OSError, ValueError) as error:
        raise UnavailableError("Gemini native package/version is unverified") from error


def managed_settings(model: str | None, max_tokens: int | None, temperature: float | None) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "security": {"auth": {"selectedType": "oauth-personal"}, "folderTrust": {"enabled": True}},
        "model": {"maxSessionTurns": 1, "skipNextSpeakerCheck": True},
        "general": {"maxAttempts": 1, "retryFetchErrors": False, "enableAutoUpdate": False,
                    "plan": {"enabled": False}},
        "tools": {"core": [], "discoveryCommand": "", "callCommand": "", "useRipgrep": False},
        "context": {"fileName": [], "includeDirectoryTree": False, "includeDirectories": []},
        "ide": {"enabled": False}, "skills": {"enabled": False}, "hooksConfig": {"enabled": False},
        "experimental": {"dynamicModelConfiguration": True, "enableAgents": False, "autoMemory": False,
                         "extensionReloading": False, "taskTracker": False,
                         "gemmaModelRouter": {"enabled": False, "autoStartServer": False}},
        "advanced": {"ignoreLocalEnv": True, "autoConfigureMemory": False},
        "telemetry": {"enabled": False}, "privacy": {"usageStatisticsEnabled": False},
    }
    if model is not None:
        settings["model"]["name"] = model
        generation: dict[str, Any] = {}
        if max_tokens is not None:
            generation["maxOutputTokens"] = max_tokens
        if temperature is not None:
            generation["temperature"] = temperature
        single = [{"model": model, "isLastResort": True, "maxAttempts": 1}]
        settings["modelConfigs"] = {
            "overrides": [{"match": {"model": model}, "modelConfig": {"generateContentConfig": generation}}],
            "modelChains": {key: single for key in ("default", "preview", "lite", "auto-default", "auto-preview")},
            "modelIdResolutions": {model: {"default": model, "contexts": []}},
        }
    return settings


class ProfileLease:
    """Nonblocking cross-process exclusion, retained on uncertain child cleanup."""

    def __init__(self, profile: GeminiLocalProfile) -> None:
        self.home = validate_home(profile)
        self.settings_path = self.home / ".gemini" / "settings.json"
        self.stream: BinaryIO | None = None
        self.original: bytes | None = None
        self.configured = False

    def acquire(self) -> None:
        if sys.platform != "win32":
            raise UnavailableError("Restricted Gemini profile lease requires Windows")
        import msvcrt

        lock = self.home / ".gta-gemini.lock"
        if lock.exists() and _aliased(lock):
            raise InvalidRequestError("Gemini profile lock is invalid")
        stream = lock.open("a+b")
        try:
            if os.fstat(stream.fileno()).st_size == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            stream.close()
            raise UnavailableError("Gemini dedicated profile is already in use") from error
        self.stream = stream
        _HELD_LEASES.add(self)
        try:
            validate_profile(self.home)
            self.settings_path.parent.mkdir(exist_ok=True)
            if self.settings_path.exists():
                if self.settings_path.stat().st_size > 16_384:
                    raise InvalidRequestError("Gemini profile settings are invalid")
                self.original = self.settings_path.read_bytes()
                try:
                    value = json.loads(self.original)
                except ValueError as error:
                    raise InvalidRequestError("Gemini profile settings are invalid") from error
                if value not in ({}, {"security": {"auth": {"selectedType": "oauth-personal"}}}):
                    raise InvalidRequestError("Dedicated Gemini profile settings must be managed by GTA")
        except BaseException:
            self.release()
            raise

    def configure(self, model: str | None, max_tokens: int | None, temperature: float | None) -> None:
        if self.stream is None:
            raise RuntimeError("Gemini settings require the profile lease")
        self.configured = True
        self.settings_path.write_text(json.dumps(managed_settings(model, max_tokens, temperature)), encoding="utf-8")

    def release(self) -> bool:
        if self.stream is None:
            return True
        try:
            if self.configured:
                if self.original is None:
                    self.settings_path.unlink(missing_ok=True)
                else:
                    self.settings_path.write_bytes(self.original)
            self.stream.close()
        except OSError:
            return False
        self.stream = None
        _HELD_LEASES.discard(self)
        return True


def child_environment(home: Path, root: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items()
           if key.upper() in {"SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC"}}
    for name in ("home", "appdata", "localappdata", "tmp", "workspace"):
        (root / name).mkdir()
    (root / "workspace" / "package.json").write_text('{"name":"gta-native-completion","version":"1.0.0"}', encoding="utf-8")
    (root / "trusted-folders.json").write_text(json.dumps({str(root / "workspace"): "DO_NOT_TRUST"}), encoding="utf-8")
    for name in ("system.json", "defaults.json"):
        (root / name).write_text("{}", encoding="utf-8")
    env.update({
        "GEMINI_CLI_HOME": str(home), "HOME": str(root / "home"), "USERPROFILE": str(root / "home"),
        "APPDATA": str(root / "appdata"), "LOCALAPPDATA": str(root / "localappdata"),
        "TEMP": str(root / "tmp"), "TMP": str(root / "tmp"), "XDG_CONFIG_HOME": str(root / "home"),
        "GEMINI_CLI_SYSTEM_SETTINGS_PATH": str(root / "system.json"),
        "GEMINI_CLI_SYSTEM_DEFAULTS_PATH": str(root / "defaults.json"),
        "GEMINI_CLI_TRUSTED_FOLDERS_PATH": str(root / "trusted-folders.json"),
        "GEMINI_CLI_NO_RELAUNCH": "1", "NO_BROWSER": "true",
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": str(root / "empty-git-config"),
    })
    return env
