"""The routes a caller configured, their in-memory credentials and services.

Credentials arrive from the caller (per route in ``initialize`` or per call) and
live only in memory as GTA ``Credentials``, whose repr is redacted. Nothing here
writes or logs them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from gta.completion.discovery import CapabilityDiscovery, Route, RouteStatusBoard
from gta.completion.errors import AuthenticationError, InvalidRequestError
from gta.completion.policy import CLIENT_TIMEOUT_CEILING_SECONDS
from gta.completion.service import (
    CompletionAdapter,
    CompletionService,
    Credentials,
    shared_limiter,
)

from .contract import CallCredentials, RouteConfig

AdapterFactory = Callable[..., CompletionAdapter]


def _default_adapters() -> Mapping[str, AdapterFactory]:
    from gta.completion.providers import API_ADAPTERS

    return API_ADAPTERS


class UnknownRouteError(InvalidRequestError):
    code = "unknown_route"


class RouteRegistry:
    def __init__(
        self, *, status: RouteStatusBoard, cache_dir: Path | None,
        adapters: Mapping[str, AdapterFactory] | None = None,
    ) -> None:
        self.status = status
        self._adapters = adapters
        self._routes: dict[str, RouteConfig] = {}
        self._services: dict[tuple[str, bool], CompletionService] = {}
        self.discovery = (
            CapabilityDiscovery(cache_dir, status=status,
                                probe_adapter=lambda provider: self._adapter(provider, native_tools=True))
            if cache_dir is not None else None
        )

    def _adapter(self, provider: str, *, native_tools: bool) -> CompletionAdapter:
        adapters = self._adapters if self._adapters is not None else _default_adapters()
        return adapters[provider](native_tools=native_tools,
                                  client_timeout_seconds=CLIENT_TIMEOUT_CEILING_SECONDS)

    def configure(self, routes: tuple[RouteConfig, ...]) -> None:
        if len({route.id for route in routes}) != len(routes):
            raise InvalidRequestError("Route IDs must be unique")
        self._routes = {route.id: route for route in routes}

    @property
    def route_ids(self) -> tuple[str, ...]:
        return tuple(self._routes)

    def config(self, route_id: str) -> RouteConfig:
        if route_id not in self._routes:
            raise UnknownRouteError(f"No configured route {route_id!r}")
        return self._routes[route_id]

    def route(self, route_id: str) -> Route:
        config = self.config(route_id)
        return Route(id=config.id, provider=config.provider, base_url=config.base_url)

    def credentials(self, route_id: str, override: CallCredentials | None) -> Credentials:
        config = self.config(route_id)
        supplied = override or config.credentials
        if supplied is None:
            raise AuthenticationError("API credential required")
        return Credentials(api_key=supplied.api_key, base_url=config.base_url or supplied.base_url)

    def key_fingerprint(self, route_id: str) -> str:
        fingerprint = self.config(route_id).key_fingerprint
        if fingerprint is None:
            raise InvalidRequestError("Capability discovery needs the route's key_fingerprint")
        return fingerprint

    def native_tools(self, route_id: str, model: str) -> bool:
        """The caller's own evidence, or a cached probe that saw a native tool call."""
        config = self.config(route_id)
        if config.native_tools:
            return True
        if self.discovery is None or config.key_fingerprint is None:
            return False
        cached = self.discovery.cached(self.route(route_id), key_fingerprint=config.key_fingerprint)
        facts = cached.facts_for(model) if cached is not None else None
        return facts is not None and facts.native_tool_calls.value is True

    def service(self, route_id: str, *, native_tools: bool) -> CompletionService:
        key = (route_id, native_tools)
        if key not in self._services:
            provider = self.config(route_id).provider
            self._services[key] = CompletionService(
                self._adapter(provider, native_tools=native_tools),
                limiter=shared_limiter(), status=self.status)
        return self._services[key]

    async def close(self) -> None:
        services, self._services = list(self._services.values()), {}
        for service in services:
            await service.close()
