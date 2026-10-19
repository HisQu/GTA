"""Persistent capability storage: one JSON file per route in a caller-owned folder.

The cache stores facts and the conditions they were learned under (key
fingerprint, GTA and adapter versions, listing digest); the discovery service
decides when they are stale. Files hold no secrets: only a caller-made key
fingerprint, never a key. A damaged or foreign file reads as absent.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError

from ..models import ContractModel
from .facts import Route, RouteCapabilities


class ProbeRecord(ContractModel):
    adapter_version: str = Field(min_length=1)
    native_tool_calls: bool
    probed_at: str


class CacheEntry(ContractModel):
    cache_version: Literal[1] = 1
    key_fingerprint: str = Field(min_length=1, max_length=200)
    gta_version: str | None
    adapter_version: str = Field(min_length=1)
    capabilities: RouteCapabilities
    probes: dict[str, ProbeRecord] = Field(default_factory=dict)


class CapabilityCache:
    """Reads and atomically writes one entry per (route id, provider, base URL)."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)

    def path_for(self, route: Route) -> Path:
        identity = json.dumps(route.to_dict(), sort_keys=True, separators=(",", ":"))
        return self.folder / f"route-{hashlib.sha256(identity.encode()).hexdigest()[:32]}.json"

    def load(self, route: Route) -> CacheEntry | None:
        path = self.path_for(route)
        try:
            entry = CacheEntry.model_validate_json(path.read_bytes())
        except (OSError, ValidationError, ValueError):
            return None
        return entry if entry.capabilities.route == route else None

    def save(self, entry: CacheEntry) -> None:
        path = self.path_for(entry.capabilities.route)
        self.folder.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=self.folder, prefix=".route-", suffix=".tmp")
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(entry.model_dump_json(indent=1).encode())
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def delete(self, route: Route) -> None:
        self.path_for(route).unlink(missing_ok=True)


__all__ = ["CacheEntry", "CapabilityCache", "ProbeRecord"]
