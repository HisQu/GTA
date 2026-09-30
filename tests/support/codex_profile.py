"""Disposable official-package layout and dedicated profile for offline tests."""

import json
import subprocess

import pytest

from gta.completion.local import CodexLocalProfile


@pytest.fixture
def codex_profile(tmp_path, monkeypatch):
    monkeypatch.setattr("gta.completion.local.codex.profile.platform.system", lambda: "Windows")
    monkeypatch.setattr("gta.completion.local.codex.profile.platform.machine", lambda: "AMD64")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    home = tmp_path / "dedicated"
    home.mkdir()
    package = tmp_path / "codex-package"
    native = package / "vendor/x86_64-pc-windows-msvc/bin/codex.exe"
    native.parent.mkdir(parents=True)
    native.write_bytes(b"offline fixture; never executed")
    (package / "package.json").write_text(json.dumps({
        "name": "@openai/codex", "version": "0.159.2-win32-x64",
        "repository": {"url": "git+https://github.com/openai/codex.git"},
    }), encoding="utf-8")
    return CodexLocalProfile(home, native)
