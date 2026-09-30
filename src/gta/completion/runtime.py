"""Non-secret, per-submission client facts shared by API and local adapters."""

from __future__ import annotations

import importlib.metadata
import json
import re

from .models import CompletionRuntimeFacts


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _gta_identity() -> tuple[str | None, str | None]:
    try:
        distribution = importlib.metadata.distribution("gta")
    except importlib.metadata.PackageNotFoundError:
        return None, None
    version = distribution.version
    try:
        raw = distribution.read_text("direct_url.json")
        source = json.loads(raw) if raw is not None else None
    except (OSError, ValueError):
        return version, None
    if isinstance(source, dict) and "dir_info" in source:
        return version, None
    vcs = source.get("vcs_info") if isinstance(source, dict) else None
    revision = vcs.get("commit_id") if isinstance(vcs, dict) else None
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision) is None:
        revision = None
    return version, revision


def completion_runtime_facts(
    adapter: object, *, sdk_name: str | None = None,
    cli_name: str | None = None, cli_version: str | None = None,
) -> CompletionRuntimeFacts:
    """Observe actual package metadata, reusing an already observed CLI version."""
    implementation = type(adapter)
    gta_version, gta_revision = _gta_identity()
    return CompletionRuntimeFacts(
        adapter_id=f"{implementation.__module__}.{implementation.__qualname__}",
        gta_version=gta_version, gta_revision=gta_revision, sdk_name=sdk_name,
        sdk_version=_package_version(sdk_name) if sdk_name is not None else None,
        cli_name=cli_name, cli_version=cli_version,
    )
