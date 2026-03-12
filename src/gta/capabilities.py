from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Literal, Optional

from google import genai
from openai import AsyncOpenAI

from gta.model_definitions import (
    GOOGLE_API_KEY_ENV,
    OPENAI_API_KEY_ENV,
    _GEMINI_MODELS_FULL,
    _OPENAI_MODELS_FULL,
    resolve_model_api,
)

CapabilitySource = Literal["live", "static", "unknown"]
ProviderType = Literal["openai", "google"]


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
    all_models = list(dict.fromkeys([*_OPENAI_MODELS_FULL.values(), *_GEMINI_MODELS_FULL.values()]))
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
        providers = ["openai", "google"]

    result: dict[ProviderType, list[str]] = {"openai": [], "google": []}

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

    return result
