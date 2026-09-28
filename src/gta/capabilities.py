from __future__ import annotations

import asyncio
import os
from dataclasses import asdict, dataclass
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
    supports_tools: Optional[bool]
    source: CapabilitySource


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
    return ModelCapabilities(
        model_name=model_name,
        provider=provider,
        context_window_tokens=raw[0],
        max_output_tokens=raw[1],
        supports_tools=raw[2],
        source=source,
    )


async def _fetch_gemini_live_capabilities(model_name: str) -> Optional[ModelCapabilities]:
    api_key = os.getenv(GOOGLE_API_KEY_ENV)
    if not api_key:
        return None

    client = None
    try:
        client = genai.Client(api_key=api_key)
        model = await client.aio.models.get(model=model_name)
        return ModelCapabilities(
            model_name=model_name,
            provider="google",
            context_window_tokens=getattr(model, "input_token_limit", None),
            max_output_tokens=getattr(model, "output_token_limit", None),
            # generateContent support does not establish function/tool calling support.
            supports_tools=None,
            source="live",
        )
    except Exception:
        return None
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
    return ModelCapabilities(
        model_name=model_name,
        provider=provider,
        context_window_tokens=None,
        max_output_tokens=None,
        supports_tools=None,
        source=source,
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
        live_caps = await _fetch_gemini_live_capabilities(resolved_model_name)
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


async def list_registered_model_capabilities(
    *,
    prefer_live: bool = True,
    max_concurrency: int = 8,
) -> list[ModelCapabilities]:
    """Return listed models' capabilities with bounded Google metadata requests."""
    if type(max_concurrency) is not int or max_concurrency < 1:
        raise ValueError("max_concurrency must be a positive integer")
    available = await list_available_models()
    entries = [
        (provider, model["name"])
        for provider, models in available.items()
        for model in models
    ]
    results: list[ModelCapabilities | None] = [None] * len(entries)
    google_live: list[tuple[int, str]] = []
    for index, (provider, model) in enumerate(entries):
        if provider == "kisski":
            # The listing has already confirmed availability; another /models
            # request per model would duplicate the same provider call.
            results[index] = _static_model_capabilities(model, "kisski") or _unknown_model_capabilities(
                model, "kisski", "live"
            )
        elif provider == "google" and prefer_live:
            google_live.append((index, model))
        else:
            results[index] = await get_model_capabilities(model, provider=provider, prefer_live=False)

    for offset in range(0, len(google_live), max_concurrency):
        batch = google_live[offset:offset + max_concurrency]
        capabilities = await asyncio.gather(*(
            get_model_capabilities(model, provider="google", prefer_live=True)
            for _, model in batch
        ))
        for (index, _), capability in zip(batch, capabilities):
            results[index] = capability
    return [capability for capability in results if capability is not None]


async def list_available_models(
    provider: Optional[ProviderType] = None,
) -> dict[ProviderType, list[dict[str, Any]]]:
    """List models visible to the configured API keys with GTA capabilities.

    The return value is JSON-compatible and groups records by provider. Each
    record has the shape ``{"name": str, "capabilities": dict}``.
    """
    providers: list[ProviderType]
    if provider is not None:
        resolve_model_api("", provider)
        providers = [provider]
    else:
        providers = ["openai", "google", "kisski"]

    model_ids: dict[ProviderType, list[str]] = {"openai": [], "google": [], "kisski": []}

    if "openai" in providers:
        openai_key = os.getenv(OPENAI_API_KEY_ENV)
        if openai_key:
            client = AsyncOpenAI(api_key=openai_key)
            try:
                models = await client.models.list()
                model_ids["openai"] = sorted({m.id for m in models.data})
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

            model_ids["google"] = await asyncio.to_thread(_list_google_models)

    if "kisski" in providers:
        kisski_key = get_kisski_api_key()
        if kisski_key:
            client = AsyncOpenAI(api_key=kisski_key, base_url=get_kisski_base_url(), max_retries=0)
            try:
                models = await client.models.list()
                model_ids["kisski"] = sorted({m.id for m in models.data})
            finally:
                await client.close()

    # The provider model endpoints expose IDs, but no consistent capability
    # schema. GTA therefore returns ``None`` for unknown values and only marks
    # a capability ``False`` when the model ID clearly identifies a feature
    # which GTA's chat/assistant clients cannot serve.
    non_chat_fragments = (
        "audio", "realtime", "tts", "transcribe", "image", "dall-e",
        "whisper", "embedding", "moderation",
    )
    result: dict[ProviderType, list[dict[str, Any]]] = {"openai": [], "google": [], "kisski": []}
    for current_provider, ids in model_ids.items():
        for model_name in ids:
            capability_data = asdict(
                await get_model_capabilities(model_name, provider=current_provider, prefer_live=False)
            )
            # The model name and provider form the outer record. Removing them
            # here avoids returning the same information twice.
            capability_data.pop("model_name")
            capability_data.pop("provider")
            is_known_non_chat_model = any(fragment in model_name.lower() for fragment in non_chat_fragments)
            capability_data["supports_chat"] = False if is_known_non_chat_model else None
            capability_data["gta_supported"] = False if is_known_non_chat_model else None
            result[current_provider].append({"name": model_name, "capabilities": capability_data})

    return result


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
