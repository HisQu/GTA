"""
Model capabilities – GTA source of truth for context-window and token limits.

This module is the **single authoritative source** for model limits inside GTA.
Downstream consumers (OPA, datamodel-workflow, etc.) should call the public
helpers instead of maintaining their own hardcoded maps.

Public API
----------
``ModelCapabilities``
    Dataclass representing limits and metadata for one model.

``get_model_capabilities(model_name, *, refresh, ttl_seconds) -> ModelCapabilities``
    Async helper for a single model.

``list_model_capabilities(*, refresh, ttl_seconds) -> list[ModelCapabilities]``
    Async helper returning capabilities for **all** registered models.

Data sources (in priority order)
---------------------------------
1. **provider_live** – live metadata from the provider API (Gemini only;
   OpenAI does not expose context-window limits via its API).
2. **provider_static** – GTA-maintained table with documented defaults.
3. **gta_fallback** – safe minimum values for models not present in the
   static table; a ``WARNING`` is logged to flag the gap.

Caching
-------
An in-memory, thread-safe TTL cache stores results per (resolved) model name.
Default TTL is 6 hours.  Pass ``refresh=True`` to bypass the cache.

Example usage
-------------
>>> import asyncio
>>> from gta.capabilities import get_model_capabilities, list_model_capabilities

>>> # Single model
>>> caps = asyncio.run(get_model_capabilities("gemini-2.5-pro"))
>>> print(caps.context_window_tokens)   # e.g. 1_048_576
>>> print(caps.source)                  # "provider_live" or "provider_static"

>>> # All models (for a capabilities table in OPA / datamodel-workflow)
>>> all_caps = asyncio.run(list_model_capabilities())
>>> for c in all_caps:
...     print(c.model_name, c.context_window_tokens)

>>> # Check whether a planned prompt would exceed the context window
>>> caps.warn_if_exceeds(prompt_tokens=900_000, label="system + history")
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional, Tuple

from google import genai

from gta.model_definitions import (
    GOOGLE_API_KEY_ENV,
    _GEMINI_MODELS_FULL,
    _OPENAI_MODELS_FULL,
    resolve_model_api,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

DEFAULT_TTL_SECONDS: int = 6 * 3600   # 6 hours

# Safe minimums used when a model is completely unknown to GTA.
_GTA_FALLBACK_CONTEXT_WINDOW: int = 8_192
_GTA_FALLBACK_MAX_OUTPUT: int = 2_048

# ---------------------------------------------------------------------------
# Static limits table
# Keys = full API model names (as returned by resolve_model_api / stored in
# *_MODELS_FULL dicts).  Values = (context_window, max_output, supports_tools).
# ---------------------------------------------------------------------------

_STATIC_LIMITS: Dict[str, Tuple[Optional[int], Optional[int], Optional[bool]]] = {
    # ── OpenAI ─────────────────────────────────────────────────────────────
    # Values from official OpenAI documentation / known specifications.
    "o3-mini":              (200_000, 100_000, True),
    "gpt-4o":               (128_000,  16_384, True),

    # GPT-5 family – published specs from OpenAI platform documentation.
    # Context window: 400,000 tokens; Max output: 128,000 tokens for all GPT-5 variants.
    "gpt-5.2-pro":          (400_000, 128_000, True),
    "gpt-5.2":              (400_000, 128_000, True),
    "gpt-5.2-chat-latest":  (400_000, 128_000, True),
    "gpt-5.1-codex":        (400_000, 128_000, True),
    "gpt-5-mini":           (400_000, 128_000, True),
    "gpt-5-nano":           (400_000, 128_000, True),

    # ── Google Gemini ───────────────────────────────────────────────────────
    # Taken from model comments in model_definitions.py and official Gemini docs.
    "models/gemini-3-pro-preview":       (1_000_000, 65_536, True),
    "models/gemini-3-flash-preview":     (1_000_000, 65_536, True),
    "models/gemini-3-pro-image-preview": (   65_536, 32_768, False),  # image-gen model
    "models/gemini-2.5-flash":           (1_000_000, 65_536, True),
    "models/gemini-2.5-pro":             (2_000_000, 65_536, True),
}


# ---------------------------------------------------------------------------
# ModelCapabilities dataclass
# ---------------------------------------------------------------------------

@dataclass
class ModelCapabilities:
    """Capabilities and token limits for a single LLM.

    Attributes
    ----------
    model_name:
        Canonical full API model name (as returned by the provider).
    context_window_tokens:
        Maximum input context size in tokens.  ``None`` if unknown.
    max_output_tokens:
        Maximum output tokens the model can generate.  ``None`` if unknown.
    supports_tools:
        Whether function / tool calling is supported.  ``None`` if unknown.
    source:
        How the data was obtained.  One of:
        ``"provider_live"``, ``"provider_static"``, ``"gta_fallback"``.
    fetched_at:
        UTC timestamp when the data was fetched or computed.
    ttl_seconds:
        Cache time-to-live in seconds.
    """

    model_name: str
    context_window_tokens: Optional[int]
    max_output_tokens: Optional[int]
    supports_tools: Optional[bool]
    source: Literal["provider_live", "provider_static", "gta_fallback"]
    fetched_at: datetime
    ttl_seconds: int

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def is_expired(self) -> bool:
        """Return ``True`` when the cache entry is older than *ttl_seconds*."""
        age = (datetime.now(timezone.utc) - self.fetched_at).total_seconds()
        return age > self.ttl_seconds

    def warn_if_exceeds(self, prompt_tokens: int, *, label: str = "prompt") -> None:
        """Log a warning when *prompt_tokens* exceeds the context window.

        Parameters
        ----------
        prompt_tokens:
            Number of tokens in the prompt / input being evaluated.
        label:
            Human-readable description of what is being checked
            (e.g. ``"system + history"``).  Used in the warning message.

        Example
        -------
        >>> caps.warn_if_exceeds(900_000, label="system + history")
        """
        limit = self.context_window_tokens
        if limit is None:
            logger.warning(
                "Context window limit for model %r is unknown (source=%r). "
                "Cannot validate %s (%d tokens).",
                self.model_name, self.source, label, prompt_tokens,
            )
            return

        if prompt_tokens > limit:
            excess = prompt_tokens - limit
            logger.warning(
                "Token budget exceeded for model %r: %s uses %d tokens but "
                "the context window is only %d tokens (%d over limit, source=%r). "
                "Consider trimming history or switching to a larger-context model.",
                self.model_name, label, prompt_tokens, limit, excess, self.source,
            )

    def __str__(self) -> str:  # pragma: no cover
        return (
            f"ModelCapabilities("
            f"model={self.model_name!r}, "
            f"context_window={self.context_window_tokens}, "
            f"max_output={self.max_output_tokens}, "
            f"supports_tools={self.supports_tools}, "
            f"source={self.source!r})"
        )


# ---------------------------------------------------------------------------
# Thread-safe in-memory TTL cache
# ---------------------------------------------------------------------------

class _CapabilitiesCache:
    """Thread-safe in-memory cache keyed by (resolved) model name."""

    def __init__(self) -> None:
        self._data: Dict[str, ModelCapabilities] = {}
        self._lock = threading.Lock()

    def get(self, model_name: str) -> Optional[ModelCapabilities]:
        """Return a non-expired cache entry, or ``None``."""
        with self._lock:
            entry = self._data.get(model_name)
            if entry is not None and not entry.is_expired():
                return entry
            return None

    def set(self, model_name: str, caps: ModelCapabilities) -> None:
        """Store *caps* under *model_name*."""
        with self._lock:
            self._data[model_name] = caps

    def invalidate(self, model_name: Optional[str] = None) -> None:
        """Remove one entry (or clear all when *model_name* is ``None``)."""
        with self._lock:
            if model_name is not None:
                self._data.pop(model_name, None)
            else:
                self._data.clear()


# Module-level cache shared across all calls.
_cache: _CapabilitiesCache = _CapabilitiesCache()


# ---------------------------------------------------------------------------
# Internal fetchers
# ---------------------------------------------------------------------------

async def _fetch_gemini_live(
    full_model_name: str,
    api_key: str,
    ttl_seconds: int,
) -> Optional[ModelCapabilities]:
    """Attempt a live fetch of *full_model_name* metadata from the Gemini API.

    Returns ``None`` on any error so that callers can fall back gracefully.
    """
    try:
        client = genai.Client(api_key=api_key)
        model_info = await client.aio.models.get(model=full_model_name)

        context_window: Optional[int] = getattr(model_info, "input_token_limit", None)
        max_output: Optional[int] = getattr(model_info, "output_token_limit", None)

        # ``supported_generation_methods`` is a list of strings such as
        # ["generateContent", "countTokens"].  Tool calling requires
        # "generateContent" support; image-only models typically lack it.
        methods: List[str] = list(getattr(model_info, "supported_generation_methods", []) or [])
        supports_tools: Optional[bool] = "generateContent" in methods if methods else None

        return ModelCapabilities(
            model_name=full_model_name,
            context_window_tokens=context_window,
            max_output_tokens=max_output,
            supports_tools=supports_tools,
            source="provider_live",
            fetched_at=datetime.now(timezone.utc),
            ttl_seconds=ttl_seconds,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Live Gemini metadata fetch failed for %r: %s. "
            "Falling back to static data.",
            full_model_name, exc,
        )
        return None


def _build_from_static(
    full_model_name: str,
    ttl_seconds: int,
) -> ModelCapabilities:
    """Return capabilities from ``_STATIC_LIMITS``, or a safe fallback."""
    row = _STATIC_LIMITS.get(full_model_name)

    if row is not None:
        ctx, out, tools = row
        return ModelCapabilities(
            model_name=full_model_name,
            context_window_tokens=ctx,
            max_output_tokens=out,
            supports_tools=tools,
            source="provider_static",
            fetched_at=datetime.now(timezone.utc),
            ttl_seconds=ttl_seconds,
        )

    # Unknown model – return safe minimum and warn loudly.
    logger.warning(
        "Model %r is not in GTA's static limits table. "
        "Returning gta_fallback values (context_window=%d, max_output=%d). "
        "Add an entry to _STATIC_LIMITS in capabilities.py for accurate budgeting.",
        full_model_name, _GTA_FALLBACK_CONTEXT_WINDOW, _GTA_FALLBACK_MAX_OUTPUT,
    )
    return ModelCapabilities(
        model_name=full_model_name,
        context_window_tokens=_GTA_FALLBACK_CONTEXT_WINDOW,
        max_output_tokens=_GTA_FALLBACK_MAX_OUTPUT,
        supports_tools=None,
        source="gta_fallback",
        fetched_at=datetime.now(timezone.utc),
        ttl_seconds=ttl_seconds,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def get_model_capabilities(
    model_name: str,
    *,
    refresh: bool = False,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
) -> ModelCapabilities:
    """Return capabilities for *model_name*.

    Parameters
    ----------
    model_name:
        Any name accepted by :func:`~gta.model_definitions.resolve_model_api`
        (short alias or full API name, e.g. ``"gemini-2.5-pro"`` or
        ``"models/gemini-2.5-pro"``).
    refresh:
        When ``True``, bypass the in-memory cache and fetch fresh data.
    ttl_seconds:
        TTL for the cache entry (only applied when a fresh value is fetched).

    Returns
    -------
    ModelCapabilities
        Capability record whose ``source`` field indicates data provenance.

    Raises
    ------
    ValueError
        If *model_name* is not recognised by GTA at all.

    Example
    -------
    >>> caps = await get_model_capabilities("gemini-2.5-pro")
    >>> caps.context_window_tokens
    2000000
    """
    # Resolve to the canonical full API name and determine the provider.
    resolved_name, api_type = resolve_model_api(model_name)

    # Cache look-up (unless refresh was requested).
    if not refresh:
        cached = _cache.get(resolved_name)
        if cached is not None:
            logger.debug("Cache hit for model %r.", resolved_name)
            return cached

    caps: ModelCapabilities

    if api_type == "google":
        api_key = os.getenv(GOOGLE_API_KEY_ENV, "")
        if api_key:
            live = await _fetch_gemini_live(resolved_name, api_key, ttl_seconds)
            if live is not None:
                _cache.set(resolved_name, live)
                return live
        else:
            logger.debug(
                "GOOGLE_API_KEY not set; skipping live Gemini fetch for %r.",
                resolved_name,
            )
        # Fall through to static / fallback.
        caps = _build_from_static(resolved_name, ttl_seconds)

    else:  # openai – no public API endpoint for limits
        caps = _build_from_static(resolved_name, ttl_seconds)

    _cache.set(resolved_name, caps)
    return caps


async def list_model_capabilities(
    *,
    refresh: bool = False,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
) -> List[ModelCapabilities]:
    """Return capabilities for **all** models registered in GTA.

    Parameters
    ----------
    refresh:
        When ``True``, bypass the cache for all models.
    ttl_seconds:
        TTL applied to freshly fetched entries.

    Returns
    -------
    list[ModelCapabilities]
        One entry per unique full API model name registered in GTA.

    Example
    -------
    >>> caps_list = await list_model_capabilities()
    >>> for c in caps_list:
    ...     print(f"{c.model_name}: {c.context_window_tokens} tokens")
    """
    # Collect unique full API names (values in the *_MODELS_FULL dicts).
    seen: set[str] = set()
    all_full_names: List[str] = []
    for full_name in list(_OPENAI_MODELS_FULL.values()) + list(_GEMINI_MODELS_FULL.values()):
        if full_name not in seen:
            seen.add(full_name)
            all_full_names.append(full_name)

    results: List[ModelCapabilities] = []
    for full_name in all_full_names:
        caps = await get_model_capabilities(full_name, refresh=refresh, ttl_seconds=ttl_seconds)
        results.append(caps)

    return results


async def list_available_models(
    *,
    provider: Literal["openai", "google"] | None = None,
    refresh: bool = False,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
) -> dict[str, list[str]]:
    """Return GTA-known model IDs grouped by provider.

    This is the public availability surface consumed by downstream UIs. It
    intentionally uses GTA's registry/capability data as the source of truth;
    callers should not maintain provider model lists locally.
    """
    capabilities = await list_model_capabilities(
        refresh=refresh,
        ttl_seconds=ttl_seconds,
    )
    grouped: dict[str, list[str]] = {"openai": [], "google": []}
    for caps in capabilities:
        _, resolved_provider = resolve_model_api(caps.model_name)
        grouped.setdefault(resolved_provider, []).append(caps.model_name)

    for key in grouped:
        grouped[key] = sorted(set(grouped[key]))

    if provider is not None:
        return {provider: grouped.get(provider, [])}
    return grouped
