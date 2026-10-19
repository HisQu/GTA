"""Capability discovery that learns each fact once and keeps it until something changes.

Johannes's rule: cache what does not change over time, and do not rediscover the
same capabilities over and over. A route's facts are rediscovered only when:

- its model listing differs (compared by digest, re-listed after ``listing_recheck``);
- the caller's key fingerprint changes (GTA never sees or stores the key here);
- GTA's version or the provider adapter's version changes;
- a real request contradicts a cached fact (``invalidate``); or
- ``max_age`` (default 7 days) passes.

The tool-use probe runs at most once per (route, model, adapter version) unless
one of these invalidates it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timedelta
from pathlib import Path

from ..models import ContractModel
from ..runtime import _gta_identity
from ..service import CompletionAdapter, Credentials
from .cache import CacheEntry, CapabilityCache, ProbeRecord
from .facts import FlagFact, ModelFacts, Route, RouteCapabilities, TokenFact
from .listing import ListedModel, ModelListing, list_models
from .probe import probe_native_tool_calls
from .status import RouteStatusBoard, utc_now

DEFAULT_MAX_AGE = timedelta(days=7)
DEFAULT_LISTING_RECHECK = timedelta(days=1)
_STALE_DIGEST = "0" * 64
_LONG_AGO = "1970-01-01T00:00:00+00:00"

Lister = Callable[[str, Credentials], Awaitable[ModelListing]]


def _default_lister(provider: str, credentials: Credentials) -> Awaitable[ModelListing]:
    return list_models(provider, credentials)


def _default_probe_adapter(provider: str) -> CompletionAdapter:
    from ..providers import API_ADAPTERS

    return API_ADAPTERS[provider](native_tools=True)


def _token(value: int | None, at: str) -> TokenFact:
    return TokenFact(value=value, source="reported", learned_at=at) if value is not None else TokenFact()


def _flag(value: bool | None, at: str) -> FlagFact:
    return FlagFact(value=value, source="reported", learned_at=at) if value is not None else FlagFact()


def reported_facts(listed: ListedModel, at: str) -> ModelFacts:
    return ModelFacts(
        model=listed.id, display_name=listed.display_name,
        context_window_tokens=_token(listed.context_window_tokens, at),
        max_output_tokens=_token(listed.max_output_tokens, at),
        thinking=_flag(listed.thinking, at),
    )


def _with_probe(facts: ModelFacts, probe: ProbeRecord | None) -> ModelFacts:
    if probe is None:
        return facts
    return facts.model_copy(update={"native_tool_calls": FlagFact(
        value=probe.native_tool_calls, source="probed", learned_at=probe.probed_at)})


def _keep_observed(fresh: ModelFacts, previous: ModelFacts | None) -> ModelFacts:
    """A measured window survives a re-listing that reports none."""
    if previous is None or fresh.context_window_tokens.source != "unknown":
        return fresh
    if previous.context_window_tokens.source == "observed":
        return fresh.model_copy(update={"context_window_tokens": previous.context_window_tokens})
    return fresh


class DiscoveryVersions(ContractModel):
    gta_version: str | None
    adapter_version: str


class CapabilityDiscovery:
    """Discovery, probes and route status over a caller-owned cache folder."""

    def __init__(
        self, cache_folder: Path, *,
        max_age: timedelta = DEFAULT_MAX_AGE,
        listing_recheck: timedelta = DEFAULT_LISTING_RECHECK,
        status: RouteStatusBoard | None = None,
        lister: Lister = _default_lister,
        probe_adapter: Callable[[str], CompletionAdapter] = _default_probe_adapter,
        adapter_versions: Mapping[str, str] | None = None,
        gta_version: str | None = None,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        if max_age <= timedelta(0) or listing_recheck <= timedelta(0):
            raise ValueError("Cache ages must be positive")
        from ..providers import ADAPTER_VERSIONS

        self.cache = CapabilityCache(cache_folder)
        self.max_age = max_age
        self.listing_recheck = listing_recheck
        self.status = status if status is not None else RouteStatusBoard(now=now)
        self._lister = lister
        self._probe_adapter = probe_adapter
        self._adapter_versions = dict(adapter_versions or ADAPTER_VERSIONS)
        self._gta_version = gta_version if gta_version is not None else _gta_identity()[0]
        self._now = now

    def versions(self, route: Route) -> DiscoveryVersions:
        return DiscoveryVersions(gta_version=self._gta_version,
                                 adapter_version=self._adapter_versions.get(route.provider, "unknown"))

    def _age(self, stamp: str) -> timedelta:
        return self._now() - datetime.fromisoformat(stamp)

    def _usable(self, entry: CacheEntry | None, route: Route, key_fingerprint: str) -> CacheEntry | None:
        """The entry if it was learned under the same key, versions and within max_age."""
        versions = self.versions(route)
        if (
            entry is None or entry.key_fingerprint != key_fingerprint
            or entry.gta_version != versions.gta_version
            or entry.adapter_version != versions.adapter_version
            or self._age(entry.capabilities.discovered_at) >= self.max_age
        ):
            return None
        return entry

    def cached(self, route: Route, *, key_fingerprint: str) -> RouteCapabilities | None:
        """Cached facts that are still valid, without any provider request."""
        entry = self._usable(self.cache.load(route), route, key_fingerprint)
        return entry.capabilities if entry is not None else None

    async def _listing(self, route: Route, credentials: Credentials) -> ModelListing:
        try:
            listing = await self._lister(route.provider, credentials)
        except BaseException as error:
            self.status.record(route.id, error)
            raise
        self.status.record(route.id, None)
        return listing

    async def discover(
        self, route: Route, credentials: Credentials, *, key_fingerprint: str, force: bool = False,
    ) -> RouteCapabilities:
        """The route's facts: from cache while valid, re-listed only when due."""
        entry = None if force else self._usable(self.cache.load(route), route, key_fingerprint)
        if entry is not None and self._age(entry.capabilities.listed_at) < self.listing_recheck:
            return entry.capabilities
        listing = await self._listing(route, credentials)
        now = self._now().isoformat()
        if entry is not None and listing.digest == entry.capabilities.listing_digest:
            entry = entry.model_copy(update={
                "capabilities": entry.capabilities.model_copy(update={"listed_at": now})})
            self.cache.save(entry)
            return entry.capabilities
        listed = {model.id for model in listing.models}
        probes = {model: record for model, record in (entry.probes if entry else {}).items()
                  if model in listed}
        previous = entry.capabilities if entry is not None else None
        models = tuple(
            _with_probe(_keep_observed(reported_facts(model, now),
                                       previous.facts_for(model.id) if previous else None),
                        probes.get(model.id))
            for model in listing.models
        )
        versions = self.versions(route)
        fresh = CacheEntry(
            key_fingerprint=key_fingerprint, gta_version=versions.gta_version,
            adapter_version=versions.adapter_version, probes=probes,
            capabilities=RouteCapabilities(route=route, listing_digest=listing.digest,
                                           discovered_at=now, listed_at=now, models=models),
        )
        self.cache.save(fresh)
        return fresh.capabilities

    async def probe(
        self, route: Route, model: str, credentials: Credentials, *,
        key_fingerprint: str, force: bool = False,
    ) -> ModelFacts:
        """Whether ``model`` calls tools natively; probed once, then cached."""
        capabilities = await self.discover(route, credentials, key_fingerprint=key_fingerprint)
        entry = self.cache.load(route)
        assert entry is not None
        record = entry.probes.get(model)
        if record is not None and record.adapter_version == entry.adapter_version and not force:
            return capabilities.facts_for(model) or _with_probe(ModelFacts(model=model), record)
        adapter = self._probe_adapter(route.provider)
        try:
            result = await probe_native_tool_calls(adapter, route.provider, model, credentials)
        except BaseException as error:
            self.status.record(route.id, error)
            raise
        finally:
            await adapter.close()
        self.status.record(route.id, None)
        facts = capabilities.facts_for(model) or ModelFacts(model=model)
        if result is None:
            return facts
        record = ProbeRecord(adapter_version=entry.adapter_version, native_tool_calls=result,
                             probed_at=self._now().isoformat())
        facts = _with_probe(facts, record)
        self._store_facts(entry, facts, probes={**entry.probes, model: record})
        return facts

    def _store_facts(self, entry: CacheEntry, facts: ModelFacts, *,
                     probes: dict[str, ProbeRecord] | None = None) -> None:
        models = tuple(
            facts if existing.model == facts.model else existing
            for existing in entry.capabilities.models
        )
        if facts.model not in {existing.model for existing in models}:
            models = (*models, facts)
        self.cache.save(entry.model_copy(update={
            "capabilities": entry.capabilities.model_copy(update={"models": models}),
            "probes": probes if probes is not None else entry.probes,
        }))

    def observe_context_window(self, route: Route, model: str, tokens: int) -> None:
        """Record a window the provider measured on a real request (an overflow error)."""
        entry = self.cache.load(route)
        if entry is None:
            return
        facts = entry.capabilities.facts_for(model) or ModelFacts(model=model)
        if facts.context_window_tokens.value == tokens:
            return
        self._store_facts(entry, facts.model_copy(update={"context_window_tokens": TokenFact(
            value=tokens, source="observed", learned_at=self._now().isoformat())}))

    def invalidate(self, route: Route, model: str | None = None) -> None:
        """A real request contradicted a cached fact: relearn it on the next use.

        With a model, its probe is dropped and the route re-listed; without one,
        the whole route is forgotten.
        """
        if model is None:
            self.cache.delete(route)
            return
        entry = self.cache.load(route)
        if entry is None:
            return
        self.cache.save(entry.model_copy(update={
            "probes": {name: record for name, record in entry.probes.items() if name != model},
            "capabilities": entry.capabilities.model_copy(update={
                "listing_digest": _STALE_DIGEST, "listed_at": _LONG_AGO,
                "models": tuple(existing for existing in entry.capabilities.models
                                if existing.model != model),
            }),
        }))


__all__ = ["DEFAULT_LISTING_RECHECK", "DEFAULT_MAX_AGE", "CapabilityDiscovery", "reported_facts"]
