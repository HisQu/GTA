from __future__ import annotations

import asyncio
import importlib
import os
from dataclasses import dataclass
from typing import Literal, Optional

from google import genai
from openai import AsyncOpenAI

from gta.model_definitions import (
    GOOGLE_API_KEY_ENV,
    OPENAI_API_KEY_ENV,
    _GEMINI_MODELS_FULL,
    _KISSKI_MODELS_FULL,
    _OPENAI_MODELS_FULL,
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
_STATIC_CAPABILITIES: dict[str, tuple[Optional[int], Optional[int], Optional[bool]]] = {
    # OpenAI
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
    # Gemini fallback values from current provider model cards (live API output).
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
    # KISSKI exposes OpenAI-compatible model IDs, but its models endpoint does
    # not publish token limits. These GTA-owned static fallbacks keep downstream
    # prompt builders from inventing model metadata when haiu specs are absent.
    "mistral-large-3-675b-instruct-2512": (262_144, 65_536, False),
    "devstral-2-123b-instruct-2512": (262_144, 65_536, False),
    "glm-4.7": (262_144, 65_536, False),
    "gpt-oss-120b": (262_144, 65_536, False),
    "gemma-4-31b-it": (262_144, 65_536, False),
    "gemma-3-27b-it": (262_144, 65_536, False),
    "meta-llama-3.1-8b-instruct": (262_144, 65_536, False),
    "qwen3.6-35b-a3b": (262_144, 65_536, False),
    "qwen3.5-397b-a17b": (262_144, 65_536, False),
    "qwen3.5-122b-a10b": (262_144, 65_536, False),
    "qwen3.5-27b": (262_144, 65_536, False),
    "qwen3-30b-a3b-instruct-2507": (262_144, 65_536, False),
    "qwen3-coder-30b-a3b-instruct": (262_144, 65_536, False),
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

    try:
        client = genai.Client(api_key=api_key)
        model = await client.aio.models.get(model=model_name)
        methods = getattr(model, "supported_generation_methods", []) or getattr(model, "supported_actions", [])
        return ModelCapabilities(
            model_name=model_name,
            provider="google",
            context_window_tokens=getattr(model, "input_token_limit", None),
            max_output_tokens=getattr(model, "output_token_limit", None),
            supports_tools=("generateContent" in methods) if methods else None,
            source="live",
        )
    except Exception:
        return None


def _fetch_haiu_kisski_capabilities(
    model_name: str,
    source: CapabilitySource = "static",
) -> Optional[ModelCapabilities]:
    try:
        llm_specs = importlib.import_module("haiu.llm_specs")
        llm_spec = getattr(llm_specs, "llm_spec")
        spec = llm_spec(model_name)
    except Exception:
        return None

    return ModelCapabilities(
        model_name=model_name,
        provider="kisski",
        context_window_tokens=getattr(spec, "context_token_limit", None),
        max_output_tokens=getattr(spec, "max_tokens", None),
        supports_tools=False,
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
        return _fetch_haiu_kisski_capabilities(model_name, source="live") or ModelCapabilities(
            model_name=model_name,
            provider="kisski",
            context_window_tokens=None,
            max_output_tokens=None,
            supports_tools=False,
            source="live",
        )
    except Exception:
        return None
    finally:
        await client.close()


async def get_model_capabilities(
    model_name: str,
    *,
    prefer_live: bool = True,
) -> ModelCapabilities:
    resolved_model_name, provider = resolve_model_api(model_name)

    if provider == "google" and prefer_live:
        live_caps = await _fetch_gemini_live_capabilities(resolved_model_name)
        if live_caps:
            return live_caps

    if provider == "kisski" and prefer_live:
        live_caps = await _fetch_kisski_live_capabilities(resolved_model_name)
        if live_caps:
            return live_caps

    if provider == "kisski":
        haiu_caps = _fetch_haiu_kisski_capabilities(resolved_model_name)
        if haiu_caps:
            return haiu_caps

    static_raw = _STATIC_CAPABILITIES.get(resolved_model_name)
    if static_raw is not None:
        return _to_model_capabilities(resolved_model_name, provider, "static", static_raw)

    return ModelCapabilities(
        model_name=resolved_model_name,
        provider=provider,
        context_window_tokens=None,
        max_output_tokens=None,
        supports_tools=None,
        source="unknown",
    )


async def list_registered_model_capabilities(
    *,
    prefer_live: bool = True,
) -> list[ModelCapabilities]:
    all_models = list(dict.fromkeys([*_OPENAI_MODELS_FULL.values(), *_GEMINI_MODELS_FULL.values(), *_KISSKI_MODELS_FULL.values()]))
    return await asyncio.gather(
        *(get_model_capabilities(model_name, prefer_live=prefer_live) for model_name in all_models)
    )


async def list_available_models(provider: Optional[ProviderType] = None) -> dict[ProviderType, list[str]]:
    """
    Lists model IDs available to the current API keys.
    """
    providers: list[ProviderType]
    if provider:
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
                ids = [m.id for m in models.data]
                result["openai"] = sorted(
                    model_id
                    for model_id in ids
                    if any(prefix in model_id for prefix in ("gpt-", "o1-", "o3-", "chatgpt"))
                )
            finally:
                await client.close()

    if "google" in providers:
        google_key = os.getenv(GOOGLE_API_KEY_ENV)
        if google_key:
            def _list_google_generate_models() -> list[str]:
                client = genai.Client(api_key=google_key)
                ids: list[str] = []
                for model in client.models.list():
                    methods = getattr(model, "supported_generation_methods", []) or getattr(
                        model, "supported_actions", []
                    )
                    if "generateContent" in methods:
                        ids.append(model.name)
                return sorted(set(ids))

            result["google"] = await asyncio.to_thread(_list_google_generate_models)

    if "kisski" in providers:
        kisski_key = get_kisski_api_key()
        if kisski_key:
            client = AsyncOpenAI(api_key=kisski_key, base_url=get_kisski_base_url(), max_retries=0)
            try:
                models = await client.models.list()
                result["kisski"] = sorted({m.id for m in models.data})
            finally:
                await client.close()

    return result
