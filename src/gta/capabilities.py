from __future__ import annotations

import asyncio
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from google import genai
from openai import AsyncOpenAI

from gta.model_definitions import (
    GOOGLE_API_KEY_ENV,
    OPENAI_API_KEY_ENV,
    get_kisski_api_key,
    get_kisski_base_url,
    resolve_model_api,
)

CapabilitySource = Literal["live", "static", "unknown"]
ProviderType = Literal["openai", "google", "kisski"]


@dataclass(slots=True)
class ModelCapabilities:
    model_name: str
    provider: ProviderType
    context_window_tokens: Optional[int]
    max_output_tokens: Optional[int]
    supports_tools: bool | None
    source: CapabilitySource
    # ``None`` means that neither GTA nor the provider exposed this capability.
    # Consumers may show such models instead of treating them as unsupported.
    supports_chat: bool | None = None
    supports_image_generation: bool | None = None
    supports_audio: bool | None = None
    gta_supported: bool | None = None


@dataclass(slots=True)
class RegisteredModelCapabilities:
    """Capability results plus non-fatal provider/cache errors."""

    models: list[ModelCapabilities]
    errors: list[dict[str, str]]
    complete: bool


_DEFAULT_CAPABILITY_CACHE_PATH = Path(".gta") / "model_capabilities.json"
_DYNAMIC_ALIAS_CACHE_TTL = timedelta(hours=24)
# When the serialized ModelCapabilities schema changes, add a cache version and
# migrate or discard old entries here instead of failing every cached model.


_NON_CHAT_MODEL_FRAGMENTS = (
    "audio", "realtime", "tts", "transcribe", "image", "dall-e",
    "whisper", "embedding", "moderation",
)


def _known_gta_support(
    model_name: str, *, known_text_model: bool = False
) -> tuple[bool | None, bool | None, bool | None, bool | None]:
    """Return GTA's conservative capability classification for a model ID."""
    name = model_name.lower()
    supports_image_generation = True if any(token in name for token in ("image", "dall-e")) else None
    supports_audio = True if any(token in name for token in ("audio", "realtime", "tts", "transcribe", "whisper")) else None
    if any(fragment in name for fragment in _NON_CHAT_MODEL_FRAGMENTS):
        return False, supports_image_generation, supports_audio, False
    if known_text_model:
        return True, supports_image_generation, supports_audio, True
    return None, supports_image_generation, supports_audio, None


# OpenAI limits are static because the models API does not currently expose them.
# Values for GPT-5.4 and GPT-5.3 Codex are from the official OpenAI model pages.
#
# KISSKI's OpenAI-compatible models endpoint currently exposes model IDs but no
# token limits. These GTA-owned values complete the live availability data.
_KISSKI_128K = (128_000, 65_536, False)
_KISSKI_128K_8K_OUT = (128_000, 8_192, False)
_KISSKI_200K_128K_OUT = (200_000, 128_000, False)
_KISSKI_256K = (262_144, 65_536, False)
_KISSKI_256K_82K_OUT = (262_144, 81_920, False)

_STATIC_CAPABILITIES: dict[ProviderType, dict[str, tuple[Optional[int], Optional[int], Optional[bool]]]] = {
    "openai": {
        "o3-mini": (200_000, 100_000, True),
        "gpt-4o": (128_000, 16_384, True),
        "gpt-5.4": (400_000, 128_000, True),
        "gpt-5.4-pro": (400_000, 128_000, True),
        "gpt-5.3-chat-latest": (400_000, 128_000, True),
        "gpt-5.3-codex": (400_000, 128_000, True),
        "gpt-5.2": (400_000, 128_000, True),
        "gpt-5.2-pro": (400_000, 128_000, True),
        "gpt-5.2-chat-latest": (400_000, 128_000, True),
        "gpt-5.2-codex": (400_000, 128_000, True),
        "gpt-5.1-codex": (400_000, 128_000, True),
        "gpt-5-mini": (400_000, 128_000, True),
        "gpt-5-nano": (400_000, 128_000, True),
    },
    # Gemini fallback values from current provider model cards (live API output).
    "google": {
        "models/gemini-2.5-flash": (1_048_576, 65_536, True),
        "models/gemini-2.5-pro": (1_048_576, 65_536, True),
        "models/gemini-2.5-flash-lite": (1_048_576, 65_536, True),
        "models/gemini-3-flash-preview": (1_048_576, 65_536, True),
        "models/gemini-3.1-pro-preview": (1_048_576, 65_536, True),
        "models/gemini-3.1-flash-lite-preview": (1_048_576, 65_536, True),
        "models/gemini-pro-latest": (1_048_576, 65_536, True),
        "models/gemini-flash-latest": (1_048_576, 65_536, True),
        "models/gemini-flash-lite-latest": (1_048_576, 65_536, True),
        "models/gemini-3-pro-image-preview": (131_072, 32_768, False),
    },
    "kisski": {
        "apertus-70b-instruct-2509": _KISSKI_128K,
        "deepseek-v4-flash": _KISSKI_128K,
        "devstral-2-123b-instruct-2512": _KISSKI_256K,
        "gemma-4-31b-it": _KISSKI_256K,
        "glm-4.7": _KISSKI_200K_128K_OUT,
        "openai-gpt-oss-120b": _KISSKI_128K,
        "medgemma-27b-it": _KISSKI_128K_8K_OUT,
        "meta-llama-3.1-8b-instruct": _KISSKI_128K,
        "mistral-medium-3.5-128b": _KISSKI_256K,
        "qwen3-30b-a3b-instruct-2507": _KISSKI_256K,
        "qwen3-coder-next": _KISSKI_256K,
        "qwen3-omni-30b-a3b-instruct": _KISSKI_256K,
        "qwen3.5-122b-a10b": _KISSKI_256K_82K_OUT,
        "qwen3.5-397b-a17b": _KISSKI_256K_82K_OUT,
        "qwen3.6-27b": _KISSKI_256K,
        "qwen3.6-35b-a3b": _KISSKI_256K,
    },
}


def _to_model_capabilities(
    model_name: str,
    provider: ProviderType,
    source: CapabilitySource,
    raw: tuple[Optional[int], Optional[int], Optional[bool]],
) -> ModelCapabilities:
    supports_chat, supports_image_generation, supports_audio, gta_supported = _known_gta_support(
        model_name, known_text_model=True
    )
    return ModelCapabilities(
        model_name=model_name,
        provider=provider,
        context_window_tokens=raw[0],
        max_output_tokens=raw[1],
        supports_tools=raw[2],
        source=source,
        supports_chat=supports_chat,
        supports_image_generation=supports_image_generation,
        supports_audio=supports_audio,
        gta_supported=gta_supported,
    )


async def _fetch_gemini_live_capabilities(model_name: str) -> Optional[ModelCapabilities]:
    api_key = os.getenv(GOOGLE_API_KEY_ENV)
    if not api_key:
        return None

    client = None
    try:
        client = genai.Client(api_key=api_key)
        model = await client.aio.models.get(model=model_name)
        supported_actions = getattr(model, "supported_actions", [])
        supports_chat, supports_image_generation, supports_audio, gta_supported = _known_gta_support(model_name)
        if "generateContent" in supported_actions:
            supports_chat = True
            gta_supported = True
        return ModelCapabilities(
            model_name=model_name,
            provider="google",
            context_window_tokens=getattr(model, "input_token_limit", None),
            max_output_tokens=getattr(model, "output_token_limit", None),
            # generateContent support does not establish function/tool calling support.
            supports_tools=None,
            source="live",
            supports_chat=supports_chat,
            supports_image_generation=supports_image_generation,
            supports_audio=supports_audio,
            gta_supported=gta_supported,
        )
    finally:
        if client is not None:
            try:
                await client.aio.aclose()
            finally:
                client.close()


def _static_model_capabilities(
    model_name: str,
    provider: ProviderType,
) -> Optional[ModelCapabilities]:
    static_raw = _STATIC_CAPABILITIES[provider].get(model_name)
    if static_raw is None:
        return None
    return _to_model_capabilities(model_name, provider, "static", static_raw)


def _unknown_model_capabilities(
    model_name: str, provider: ProviderType, source: CapabilitySource = "unknown"
) -> ModelCapabilities:
    supports_chat, supports_image_generation, supports_audio, gta_supported = _known_gta_support(model_name)
    return ModelCapabilities(
        model_name=model_name,
        provider=provider,
        context_window_tokens=None,
        max_output_tokens=None,
        supports_tools=None,
        source=source,
        supports_chat=supports_chat,
        supports_image_generation=supports_image_generation,
        supports_audio=supports_audio,
        gta_supported=gta_supported,
    )


async def _fetch_kisski_live_capabilities(model_name: str) -> Optional[ModelCapabilities]:
    api_key = get_kisski_api_key()
    if not api_key:
        return None

    client = AsyncOpenAI(api_key=api_key, base_url=get_kisski_base_url(), max_retries=0)
    try:
        models = await client.models.list()
        ids = {m.id for m in models.data}
        if model_name not in ids:
            return None
        # KISSKI confirms availability but does not expose limits. Fall back to
        # GTA-owned static metadata instead of returning an unusable live shell.
        return _static_model_capabilities(model_name, "kisski") or _unknown_model_capabilities(
            model_name, "kisski", "live"
        )
    except Exception:
        return None
    finally:
        await client.close()


async def get_model_capabilities(
    model_name: str,
    *,
    provider: ProviderType,
    prefer_live: bool = True,
) -> ModelCapabilities:
    resolved_model_name, provider = resolve_model_api(model_name, provider)

    if provider == "google" and prefer_live:
        try:
            live_caps = await _fetch_gemini_live_capabilities(resolved_model_name)
        except Exception:
            live_caps = None
        if live_caps:
            return live_caps

    if provider == "kisski" and prefer_live:
        live_caps = await _fetch_kisski_live_capabilities(resolved_model_name)
        if live_caps:
            return live_caps

    static_caps = _static_model_capabilities(resolved_model_name, provider)
    if static_caps is not None:
        return static_caps

    return _unknown_model_capabilities(resolved_model_name, provider)


def _load_capability_cache(path: Path, errors: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("models", {})
    except (OSError, json.JSONDecodeError) as exc:
        errors.append({"provider": "cache", "operation": "read", "error_type": type(exc).__name__, "message": str(exc)})
        return {}


def _cache_is_fresh(model_name: str, entry: dict[str, Any]) -> bool:
    # Extend this rule if a provider introduces further moving aliases. Fixed,
    # versioned IDs deliberately have no TTL because their capabilities should
    # not change after publication.
    if not model_name.lower().endswith("-latest"):
        return True
    try:
        fetched_at = datetime.fromisoformat(entry["fetched_at"])
    except (KeyError, TypeError, ValueError):
        return False
    return datetime.now(timezone.utc) - fetched_at < _DYNAMIC_ALIAS_CACHE_TTL


def _write_capability_cache(path: Path, cache: dict[str, dict[str, Any]], errors: list[dict[str, str]]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"models": cache}, indent=2), encoding="utf-8")
    except OSError as exc:
        errors.append({"provider": "cache", "operation": "write", "error_type": type(exc).__name__, "message": str(exc)})


async def list_registered_model_capabilities(
    *,
    prefer_live: bool = True,
    max_concurrency: int = 8,
    cache_path: Path | None = None,
) -> RegisteredModelCapabilities:
    """Return cached capabilities, refreshing only new models and stale aliases.

    Provider failures are retried by the provider SDK where supported. After a
    final failure, cached/static data is returned where possible and the error
    is included in ``errors`` instead of silently returning an empty list.
    """
    if type(max_concurrency) is not int or max_concurrency < 1:
        raise ValueError("max_concurrency must be a positive integer")
    errors: list[dict[str, str]] = []
    cache = _load_capability_cache(cache_path or _DEFAULT_CAPABILITY_CACHE_PATH, errors)
    entries: list[tuple[ProviderType, str]] = []
    for current_provider in ("openai", "google", "kisski"):
        try:
            available = await list_available_models(provider=current_provider)
            entries.extend(
                (
                    current_provider,
                    model["name"] if isinstance(model, dict) else model,
                )
                for model in available[current_provider]
            )
        except Exception as exc:
            # Keep processing the remaining providers. Consumers receive this
            # failure in ``errors`` and can still show cached/other results.
            errors.append({"provider": current_provider, "operation": "list_models", "error_type": type(exc).__name__, "message": str(exc)})

    results: list[ModelCapabilities | None] = [None] * len(entries)
    google_pending: list[tuple[int, str]] = []
    for index, (current_provider, model_name) in enumerate(entries):
        key = f"{current_provider}:{model_name}"
        cached = cache.get(key)
        if cached and (not prefer_live or _cache_is_fresh(model_name, cached)):
            try:
                results[index] = ModelCapabilities(**cached["capabilities"])
                continue
            except (KeyError, TypeError):
                errors.append({"provider": current_provider, "operation": "read_cache", "error_type": "InvalidCacheEntry", "message": model_name})
        if current_provider == "google" and prefer_live:
            # New Google IDs and expired aliases are the only models that need
            # a live capability request. This keeps repeated UI loads fast.
            google_pending.append((index, model_name))
            continue
        try:
            if current_provider == "kisski":
                # The preceding provider listing already confirmed availability;
                # do not issue one additional /models request per model.
                capability = _static_model_capabilities(model_name, "kisski") or _unknown_model_capabilities(
                    model_name, "kisski", "live"
                )
            else:
                capability = await get_model_capabilities(model_name, provider=current_provider, prefer_live=False)
        except Exception as exc:
            errors.append({"provider": current_provider, "operation": "fetch_capabilities", "error_type": type(exc).__name__, "message": str(exc)})
            capability = _static_model_capabilities(model_name, current_provider) or _unknown_model_capabilities(model_name, current_provider)
        results[index] = capability
        cache[key] = {"fetched_at": datetime.now(timezone.utc).isoformat(), "capabilities": asdict(capability)}

    for offset in range(0, len(google_pending), max_concurrency):
        # Preserve bounded fan-out: raising this limit can hit provider quotas;
        # lowering it trades response time for gentler provider usage.
        batch = google_pending[offset:offset + max_concurrency]
        fetched = await asyncio.gather(
            *(_fetch_gemini_live_capabilities(model_name) for _, model_name in batch),
            return_exceptions=True,
        )
        for (index, model_name), fetched_capability in zip(batch, fetched):
            if isinstance(fetched_capability, Exception) or fetched_capability is None:
                exc = fetched_capability if isinstance(fetched_capability, Exception) else RuntimeError("No live capability response")
                errors.append({"provider": "google", "operation": "fetch_capabilities", "error_type": type(exc).__name__, "message": str(exc)})
                capability = _static_model_capabilities(model_name, "google") or _unknown_model_capabilities(model_name, "google")
            else:
                capability = fetched_capability
            results[index] = capability
            cache[f"google:{model_name}"] = {"fetched_at": datetime.now(timezone.utc).isoformat(), "capabilities": asdict(capability)}

    _write_capability_cache(cache_path or _DEFAULT_CAPABILITY_CACHE_PATH, cache, errors)
    return RegisteredModelCapabilities(models=[capability for capability in results if capability is not None], errors=errors, complete=not errors)


async def list_available_models(provider: Optional[ProviderType] = None) -> dict[ProviderType, list[dict[str, Any]]]:
    """
    Lists model IDs available to the current API keys.
    """
    providers: list[ProviderType]
    if provider is not None:
        resolve_model_api("", provider)
        providers = [provider]
    else:
        providers = ["openai", "google", "kisski"]

    result: dict[ProviderType, list[str]] = {"openai": [], "google": [], "kisski": []}

    if "openai" in providers:
        openai_key = os.getenv(OPENAI_API_KEY_ENV)
        if openai_key:
            client = AsyncOpenAI(api_key=openai_key)
            try:
                models = await client.models.list()
                result["openai"] = sorted({model.id for model in models.data})
            finally:
                await client.close()

    if "google" in providers:
        google_key = os.getenv(GOOGLE_API_KEY_ENV)
        if google_key:
            def _list_google_models() -> list[str]:
                client = genai.Client(api_key=google_key)
                try:
                    return sorted({model.name for model in client.models.list()})
                finally:
                    client.close()

            result["google"] = await asyncio.to_thread(_list_google_models)

    if "kisski" in providers:
        kisski_key = get_kisski_api_key()
        if kisski_key:
            client = AsyncOpenAI(api_key=kisski_key, base_url=get_kisski_base_url(), max_retries=0)
            try:
                models = await client.models.list()
                result["kisski"] = sorted({model.id for model in models.data})
            finally:
                await client.close()

    # Keep every provider model visible. The nested capability record lets a
    # caller decide what belongs in a Chat, Assistant, or admin UI.
    records: dict[ProviderType, list[dict[str, Any]]] = {"openai": [], "google": [], "kisski": []}
    for current_provider, model_ids in result.items():
        for model_name in model_ids:
            capability_data = asdict(
                await get_model_capabilities(model_name, provider=current_provider, prefer_live=False)
            )
            capability_data.pop("model_name")
            capability_data.pop("provider")
            records[current_provider].append({"name": model_name, "capabilities": capability_data})
    return records

# This function was genereated by codex. It can be used to list all available models 
# and their capabilities for each provider. It fetches the model IDs from the OpenAI, 
# Google, and KISSKI APIs and returns a dictionary containing the model IDs for each 
# provider. The result will be a .json-list with this structure:
# {provider: [
#   {name: model_id, capabilities: 
#       {   context_window_tokens: int, 
#           max_output_tokens: int, 
#           supports_chat: bool, 
#           supports_tools: bool, 
#           supports_image_generation: bool, 
#           supports_audio: bool, 
#           gta_supported: bool}}]}
async def list_available_model_details(
    provider: Optional[ProviderType] = None,
) -> dict[ProviderType, list[dict[str, Any]]]:
    """Backward-compatible alias for the detailed model listing."""
    return await list_available_models(provider=provider)


async def _print_available_models() -> None:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    available = await list_available_models()
    for provider, models in available.items():
        print(f"{provider}:")
        if not models:
            print("  (none)")
            continue
        for model in models:
            print(f"  {model}")


if __name__ == "__main__":
    asyncio.run(_print_available_models())
