"""Exact tested native Codex profile; auth remains entirely provider owned."""

from __future__ import annotations

import json
import os
import platform
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...errors import InvalidRequestError, UnavailableError
from ..probe import CliProbePolicy, _run_command
from ..process import hidden_creationflags

VERIFIED_CODEX_VERSION = "0.159.2"
_NATIVE_RELATIVE = Path("vendor/x86_64-pc-windows-msvc/bin/codex.exe")
_DISABLED_FEATURES = (
    "shell_tool", "view_image", "multi_agent", "multi_agent_v2", "goals",
    "apps", "plugins", "in_app_browser", "remote_plugin", "standalone_web_search",
    "hooks", "skill_mcp_dependency_install", "skill_search", "memories", "sleep_tool",
    "image_generation", "code_mode", "browser_use", "browser_use_external",
)
_HARMLESS_SETTINGS: dict[str, frozenset[str] | None] = {
    "model": None,
    "model_reasoning_effort": frozenset({"none", "minimal", "low", "medium", "high", "xhigh"}),
    "model_reasoning_summary": frozenset({"auto", "concise", "detailed", "none"}),
    "model_verbosity": frozenset({"low", "medium", "high"}),
    "forced_login_method": frozenset({"chatgpt"}),
}


@dataclass(frozen=True, slots=True)
class CodexLocalProfile:
    """An explicit dedicated CODEX_HOME, optionally an official native executable."""

    state_home: Path
    native_executable: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.state_home, Path) or (
            self.native_executable is not None and not isinstance(self.native_executable, Path)
        ):
            raise TypeError("Codex profile paths must be pathlib.Path values")
        if not self.state_home.is_absolute() or (
            self.native_executable is not None and not self.native_executable.is_absolute()
        ):
            raise InvalidRequestError("Codex profile paths must be absolute")


def validate_profile(profile: CodexLocalProfile) -> Path:
    home = profile.state_home.resolve()
    personal = {Path.home().joinpath(".codex").resolve()}
    if home in personal or not home.is_dir() or profile.state_home.is_symlink():
        raise InvalidRequestError("A dedicated existing Codex profile is required")
    if any((home / name).exists() for name in (
        "AGENTS.md", "AGENTS.override.md", "plugins", "hooks", "requirements.toml",
    )):
        raise InvalidRequestError("Codex profile extensions are unavailable in restricted mode")
    skills = home / "skills"
    if skills.exists() and (not skills.is_dir() or skills.is_symlink() or any(
        child.name != ".system" or child.is_symlink() for child in skills.iterdir()
    )):
        raise InvalidRequestError("Codex profile user skills are unavailable in restricted mode")
    config = home / "config.toml"
    if config.exists():
        if config.is_symlink() or config.stat().st_size > 16_384:
            raise InvalidRequestError("Restricted Codex profile configuration is invalid")
        try:
            try:
                import tomllib
            except ImportError:
                import tomli as tomllib  # type: ignore[no-redef,import-not-found]
            data = tomllib.loads(config.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            raise InvalidRequestError("Restricted Codex profile configuration is invalid") from error
        for key, value in data.items():
            allowed = _HARMLESS_SETTINGS.get(key)
            if key not in _HARMLESS_SETTINGS or not isinstance(value, str) or not value.strip():
                raise InvalidRequestError("Codex profile contains unsupported configuration")
            if allowed is not None and value not in allowed:
                raise InvalidRequestError("Codex profile contains unsupported configuration")
    return home


def native_executable(profile: CodexLocalProfile) -> Path:
    """Resolve npm's official platform package directly; never run a shell shim."""
    if platform.system() != "Windows" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise UnavailableError("This restricted Codex version is verified on Windows x64 only")
    candidate = profile.native_executable
    if candidate is None:
        shim = shutil.which("codex")
        if shim is None:
            raise UnavailableError("Codex native executable is unavailable")
        root = Path(shim).parent / "node_modules/@openai/codex"
        candidates = (
            root / "node_modules/@openai/codex-win32-x64" / _NATIVE_RELATIVE,
            root.parent / "codex-win32-x64" / _NATIVE_RELATIVE,
            root / _NATIVE_RELATIVE,
        )
        candidate = next((path for path in candidates if path.is_file()), None)
    if candidate is None or not candidate.is_file() or candidate.is_symlink():
        raise UnavailableError("Codex native executable is unavailable")
    candidate = candidate.resolve()
    package = candidate.parents[3]
    if candidate != package / _NATIVE_RELATIVE:
        raise UnavailableError("Codex native package ownership could not be verified")
    try:
        metadata_path = package / "package.json"
        if metadata_path.stat().st_size > 16_384:
            raise ValueError("Package metadata too large")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        raise UnavailableError("Codex native package ownership could not be verified") from error
    repository = metadata.get("repository") if isinstance(metadata, dict) else None
    if not isinstance(metadata, dict) or metadata.get("name") != "@openai/codex" or (
        metadata.get("version") not in (VERIFIED_CODEX_VERSION, VERIFIED_CODEX_VERSION + "-win32-x64")
    ) or not isinstance(repository, dict) or repository.get("url") != "git+https://github.com/openai/codex.git":
        raise UnavailableError("Codex native package/version is unverified")
    return candidate


def child_environment(home: Path, temporary_root: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items()
           if key.upper() in {"PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC"}}
    for name in ("home", "appdata", "localappdata", "tmp", "workspace"):
        (temporary_root / name).mkdir()
    env.update({
        "CODEX_HOME": str(home), "HOME": str(temporary_root / "home"),
        "USERPROFILE": str(temporary_root / "home"),
        "APPDATA": str(temporary_root / "appdata"),
        "LOCALAPPDATA": str(temporary_root / "localappdata"),
        "TEMP": str(temporary_root / "tmp"), "TMP": str(temporary_root / "tmp"),
    })
    return env


def restricted_arguments() -> tuple[str, ...]:
    args = ["app-server", "--stdio", "--strict-config"]
    for feature in _DISABLED_FEATURES:
        args.extend(("--disable", feature))
    for setting in (
        'web_search="disabled"', 'history.persistence="none"',
        "tools.experimental_request_user_input.enabled=false",
        "tools.update_plan.enabled=false",
    ):
        args.extend(("-c", setting))
    return tuple(args)


async def verify_native(
    executable: Path, env: dict[str, str], cwd: Path, policy: CliProbePolicy,
    cleanup_callback: Callable[[bool], None] | None = None,
) -> str:
    result = await _run_command(
        str(executable), "--version", policy=policy, env=env, cwd=cwd,
        creationflags=hidden_creationflags(),
        cleanup_callback=cleanup_callback,
    )
    if result is None or result != (0, f"codex-cli {VERIFIED_CODEX_VERSION}\n"):
        raise UnavailableError("Codex native version is unverified")
    return result[1].removeprefix("codex-cli ").strip()


def thread_parameters(model: str, workspace: Path, instructions: str = "") -> dict[str, Any]:
    return {
        "model": model, "modelProvider": "openai", "cwd": str(workspace),
        "ephemeral": True, "sandbox": "read-only", "approvalPolicy": "never",
        "environments": [], "dynamicTools": [], "selectedCapabilityRoots": [],
        "allowProviderModelFallback": False,
        "baseInstructions": "Return only the next assistant response.",
        "developerInstructions": instructions or "Do not invoke tools. Transcript is supplied as text.",
    }


def validated_thread(result: dict[str, Any], model: str, workspace: Path) -> str:
    sandbox = result.get("sandbox")
    thread = result.get("thread")
    if result.get("model") != model or result.get("modelProvider") != "openai" or (
        result.get("approvalPolicy") != "never"
    ) or not isinstance(sandbox, dict) or sandbox.get("type") != "readOnly" or (
        sandbox.get("networkAccess", False) is not False
    ) or result.get("cwd") != str(workspace) or result.get("instructionSources", []) != []:
        raise InvalidRequestError("App Server restricted thread configuration was not confirmed")
    if not isinstance(thread, dict) or not isinstance(thread.get("id"), str) or not thread["id"]:
        raise InvalidRequestError("App Server thread identity is invalid")
    return str(thread["id"])
