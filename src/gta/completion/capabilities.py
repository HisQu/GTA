"""Offline connection facts, separate from live availability and model discovery."""

from __future__ import annotations

from dataclasses import dataclass

from .models import ConnectionMode


@dataclass(frozen=True, slots=True)
class ConnectionCapabilities:
    """Known transport support; None means this contract has no evidence."""

    supported: bool | None
    supports_temperature: bool | None
    supports_max_output_tokens: bool | None = None
    supports_retained_sessions: bool = False


# Local names identify the CLI boundary, not a ready or installed executable.
_CONNECTION_MODES: dict[str, frozenset[ConnectionMode]] = {
    "openai": frozenset({"api", "local"}),
    "google": frozenset({"api", "local"}),
    "kisski": frozenset({"api"}),
    "anthropic": frozenset({"api", "local"}),
}
_TEMPERATURE_SUPPORT: dict[tuple[str, ConnectionMode], bool] = {
    ("anthropic", "local"): False,
    ("openai", "local"): False,
    ("google", "local"): True,
}
_OUTPUT_CAP_SUPPORT: dict[tuple[str, ConnectionMode], bool] = {
    ("openai", "api"): True,
    ("google", "api"): True,
    ("kisski", "api"): True,
    ("anthropic", "api"): True,
    ("anthropic", "local"): True,
    ("openai", "local"): False,
    ("google", "local"): True,
}


def connection_capabilities(provider: str, connection_mode: ConnectionMode) -> ConnectionCapabilities:
    """Return known connection facts without credentials, SDKs, probes or I/O.

    API temperature support depends on the exact model, so a provider name alone
    cannot establish it. Mock connections deliberately accept fixture identities.
    """
    if connection_mode == "mock":
        return ConnectionCapabilities(supported=True, supports_temperature=None)
    modes = _CONNECTION_MODES.get(provider)
    return ConnectionCapabilities(
        supported=connection_mode in modes if modes is not None else None,
        supports_temperature=_TEMPERATURE_SUPPORT.get((provider, connection_mode)),
        supports_max_output_tokens=_OUTPUT_CAP_SUPPORT.get((provider, connection_mode)),
        supports_retained_sessions=(provider, connection_mode) == ("openai", "api"),
    )
