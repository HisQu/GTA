from __future__ import annotations

import asyncio
import importlib
import os
from collections.abc import AsyncIterable, Collection, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Optional, cast

from dotenv import load_dotenv
from google import genai
from openai import AsyncOpenAI

from gta.completion.errors import (
    AuthenticationError,
    GTAProviderError,
    InvalidRequestError,
    UnavailableError,
)
from gta.completion.providers._common import close_provider_client, translate_error
from gta.completion.service import Credentials
from gta.model_definitions import (
    DEFAULT_KISSKI_BASE_URL,
    GOOGLE_API_KEY_ENV,
    OPENAI_API_KEY_ENV,
    get_kisski_api_key,
    get_kisski_base_url,
)
from gta.model_filter import is_text_generation_candidate, model_modalities

CapabilitySource = Literal["live", "static", "unknown"]
ProviderType = Literal["openai", "google", "kisski", "anthropic"]


class _Unset:
    pass


_OMITTED = _Unset()


@dataclass(slots=True)
class ModelCapabilities:
    model_name: str
    provider: ProviderType
    context_window_tokens: Optional[int]
    max_output_tokens: Optional[int]
    supports_tools: Optional[bool]
    source: CapabilitySource
    # None means neither GTA nor the provider established the capability; callers
    # may still offer such models. gta_supported: usable through GTA's chat paths.
    supports_chat: Optional[bool] = None
    supports_image_generation: Optional[bool] = None
    supports_audio: Optional[bool] = None
    gta_supported: Optional[bool] = None

    @property
    def display_name(self) -> str:
        """Friendly catalogue label; the exact model_name remains the request ID."""
        return self.model_name.removeprefix("models/")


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
        # LM Studio's ID for the same model on an OpenAI-compatible local server (#21).
        "qwen/qwen3.6-27b": _KISSKI_256K,
    },
    "anthropic": {},
}


def _modality_fields(
    model_name: str, provider: ProviderType, *,
    supported_actions: Collection[str] | None = None, known_text_model: bool = False,
) -> dict[str, Optional[bool]]:
    chat, image, audio = model_modalities(
        model_name, provider, supported_actions=supported_actions,
        known_text_model=known_text_model,
    )
    return {
        "supports_chat": chat, "supports_image_generation": image,
        "supports_audio": audio, "gta_supported": chat,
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
        **_modality_fields(model_name, provider, known_text_model=True),
    )


def _provider(provider: str) -> ProviderType:
    if provider not in ("openai", "google", "kisski", "anthropic"):
        raise InvalidRequestError("Unsupported model provider")
    return cast(ProviderType, provider)


def _explicit_key(credentials: Credentials | None) -> str:
    if credentials is None or not credentials.api_key or not credentials.api_key.strip():
        raise AuthenticationError("API credential required")
    return credentials.api_key


async def _fetch_gemini_live_capabilities(
    model_name: str, credentials: Credentials | None | _Unset = _OMITTED
) -> Optional[ModelCapabilities]:
    api_key = os.getenv(GOOGLE_API_KEY_ENV) if isinstance(credentials, _Unset) else _explicit_key(credentials)
    if not api_key:
        return None

    client = None
    try:
        client = genai.Client(api_key=api_key, http_options=genai.types.HttpOptions(
            timeout=60_000,
            retry_options=genai.types.HttpRetryOptions(attempts=1),
        ))
        model = await asyncio.wait_for(client.aio.models.get(model=model_name), 60.0)
        actions = getattr(model, "supported_actions", None)
        return ModelCapabilities(
            model_name=model_name,
            provider="google",
            context_window_tokens=getattr(model, "input_token_limit", None),
            max_output_tokens=getattr(model, "output_token_limit", None),
            # generateContent support does not establish function/tool calling support.
            supports_tools=None,
            source="live",
            **_modality_fields(
                model_name, "google",
                supported_actions=actions if isinstance(actions, (list, tuple, set, frozenset)) else None,
            ),
        )
    except Exception as error:
        if not isinstance(credentials, _Unset):
            raise translate_error(error, provider="google", model=model_name, timeout_seconds=60.0) from None
        return None
    finally:
        if client is not None:
            await close_provider_client(client, google=True)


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
        **_modality_fields(model_name, provider),
    )


def get_static_model_capabilities(
    model_name: str, *, provider: ProviderType
) -> ModelCapabilities:
    """Return GTA's provider-scoped metadata without I/O or a second cache."""
    provider = _provider(provider)
    if not isinstance(model_name, str) or not model_name.strip():
        raise InvalidRequestError("Model ID required")
    return _static_model_capabilities(model_name, provider) or _unknown_model_capabilities(
        model_name, provider
    )


async def _fetch_kisski_live_capabilities(
    model_name: str, credentials: Credentials | None | _Unset = _OMITTED
) -> Optional[ModelCapabilities]:
    api_key = get_kisski_api_key() if isinstance(credentials, _Unset) else _explicit_key(credentials)
    if not api_key:
        return None

    if isinstance(credentials, _Unset):
        base_url = get_kisski_base_url()
    else:
        assert credentials is not None  # _explicit_key already rejected it.
        base_url = credentials.base_url or DEFAULT_KISSKI_BASE_URL
    if not base_url:
        raise InvalidRequestError("KISSKI base URL required")
    client = None
    try:
        client = AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=60.0)
        ids = set(await asyncio.wait_for(_collect_model_ids(client.models.list()), 60.0))
        if model_name not in ids:
            return None
        # KISSKI confirms availability but does not expose limits. Fall back to
        # GTA-owned static metadata instead of returning an unusable live shell.
        return _static_model_capabilities(model_name, "kisski") or _unknown_model_capabilities(
            model_name, "kisski", "live"
        )
    except Exception as error:
        if not isinstance(credentials, _Unset):
            raise translate_error(error, provider="kisski", model=model_name, timeout_seconds=60.0) from None
        return None
    finally:
        if client is not None:
            await close_provider_client(client)


async def get_model_capabilities(
    model_name: str,
    *,
    provider: ProviderType,
    prefer_live: bool = True,
    credentials: Credentials | None | _Unset = _OMITTED,
) -> ModelCapabilities:
    provider = _provider(provider)
    if not isinstance(model_name, str) or not model_name.strip():
        raise InvalidRequestError("Model ID required")
    resolved_model_name = model_name

    if provider == "google" and prefer_live:
        if isinstance(credentials, _Unset):
            live_caps = await _fetch_gemini_live_capabilities(resolved_model_name)
        else:
            live_caps = await _fetch_gemini_live_capabilities(resolved_model_name, credentials)
        if live_caps:
            return live_caps

    if provider == "kisski" and prefer_live:
        if isinstance(credentials, _Unset):
            live_caps = await _fetch_kisski_live_capabilities(resolved_model_name)
        else:
            live_caps = await _fetch_kisski_live_capabilities(resolved_model_name, credentials)
        if live_caps:
            return live_caps

    return get_static_model_capabilities(resolved_model_name, provider=provider)


async def list_registered_model_capabilities(
    *,
    prefer_live: bool = True,
    max_concurrency: int = 8,
    credentials_by_provider: Mapping[ProviderType, Credentials] | _Unset = _OMITTED,
    text_generation_only: bool = False,
) -> list[ModelCapabilities]:
    """Return listed models' capabilities with bounded Google metadata requests."""
    if type(max_concurrency) is not int or max_concurrency < 1:
        raise ValueError("max_concurrency must be a positive integer")
    explicit_credentials = None if isinstance(credentials_by_provider, _Unset) else credentials_by_provider
    available = (
        await list_available_models(text_generation_only=text_generation_only)
        if explicit_credentials is None
        else await list_available_models(
            credentials_by_provider=explicit_credentials,
            text_generation_only=text_generation_only,
        )
    )
    entries = [(provider, model) for provider, models in available.items() for model in models]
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
        if explicit_credentials is None:
            lookups = [
                get_model_capabilities(model, provider="google", prefer_live=True)
                for _, model in batch
            ]
        else:
            lookups = [
                get_model_capabilities(
                    model, provider="google", prefer_live=True,
                    credentials=explicit_credentials["google"],
                )
                for _, model in batch
            ]
        capabilities = await asyncio.gather(*lookups)
        for (index, _), capability in zip(batch, capabilities):
            results[index] = capability
    return [capability for capability in results if capability is not None]


async def _list_models(
    provider: ProviderType, key: str, *, base_url: str | None = None,
    explicit: bool = False, text_generation_only: bool = False,
) -> list[str]:
    """One provider listing path; explicit calls sanitize SDK failures."""
    try:
        return await asyncio.wait_for(
            _raw_list_models(
                provider, key, base_url=base_url,
                text_generation_only=text_generation_only,
            ),
            timeout=60.0,
        )
    except Exception as error:
        if not explicit:
            raise
        if isinstance(error, GTAProviderError):
            raise
        raise translate_error(error, provider=provider, model="", timeout_seconds=60.0) from None


async def _raw_list_models(
    provider: ProviderType, key: str, *, base_url: str | None,
    text_generation_only: bool,
) -> list[str]:
    if provider in ("openai", "kisski"):
        client = None
        try:
            client = (
                AsyncOpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=60.0)
                if provider == "kisski"
                else AsyncOpenAI(api_key=key, max_retries=0, timeout=60.0)
            )
            ids = await _collect_model_ids(client.models.list())
            return (
                [model for model in ids if is_text_generation_candidate(model, provider)]
                if text_generation_only else ids
            )
        finally:
            if client is not None:
                await close_provider_client(client)
    if provider == "google":
        google_client = None
        try:
            google_client = genai.Client(api_key=key, http_options=genai.types.HttpOptions(
                timeout=60_000,
                retry_options=genai.types.HttpRetryOptions(attempts=1),
            ))
            pager = await google_client.aio.models.list()
            google_ids: set[str] = set()
            async for item in pager:
                if item.name:
                    model_id = str(item.name)
                    if text_generation_only:
                        actions = getattr(item, "supported_actions", None)
                        if not isinstance(actions, (list, tuple, set, frozenset)):
                            actions = getattr(item, "supported_generation_methods", None)
                        if not isinstance(actions, (list, tuple, set, frozenset)):
                            actions = None
                        if not is_text_generation_candidate(
                            model_id, provider, supported_actions=actions,
                        ):
                            continue
                    google_ids.add(model_id)
            return sorted(google_ids)
        finally:
            if google_client is not None:
                await close_provider_client(google_client, google=True)
    try:
        sdk = importlib.import_module("anthropic")
    except ImportError as error:
        raise UnavailableError("Install the optional Anthropic SDK for model discovery") from error
    client = None
    try:
        client = sdk.AsyncAnthropic(api_key=key, max_retries=0, timeout=60.0)
        ids = await _collect_model_ids(client.models.list())
        return (
            [model for model in ids if is_text_generation_candidate(model, provider)]
            if text_generation_only else ids
        )
    finally:
        if client is not None:
            await close_provider_client(client)


async def _collect_model_ids(listing: AsyncIterable[object]) -> list[str]:
    """Consume every page through the SDK async paginator."""
    ids: set[str] = set()
    async for item in listing:
        model_id = getattr(item, "id", None)
        if model_id:
            ids.add(str(model_id))
    return sorted(ids)


async def list_available_models(
    provider: Optional[ProviderType] = None,
    *,
    credentials_by_provider: Mapping[ProviderType, Credentials] | _Unset = _OMITTED,
    text_generation_only: bool = False,
) -> dict[ProviderType, list[str]]:
    """
    Lists model IDs available to the current API keys.

    The opt-in filter removes known non-text/specialist model families. An
    unknown ID remains a candidate, not a guarantee of endpoint compatibility.
    """
    if not isinstance(credentials_by_provider, _Unset):
        if not isinstance(credentials_by_provider, Mapping):
            raise InvalidRequestError("Provider credentials must be a mapping")
        selected = [_provider(provider)] if provider is not None else [
            _provider(name) for name in credentials_by_provider
        ]
        explicit_result: dict[ProviderType, list[str]] = {name: [] for name in selected}
        for name in selected:
            if name not in credentials_by_provider:
                raise AuthenticationError("API credential required")
            credentials = credentials_by_provider[name]
            key = _explicit_key(credentials)
            explicit_result[name] = await _list_models(
                name, key, base_url=credentials.base_url or DEFAULT_KISSKI_BASE_URL,
                explicit=True, text_generation_only=text_generation_only,
            )
        return explicit_result

    providers: list[ProviderType]
    if provider is not None:
        _provider(provider)
        providers = [provider]
    else:
        providers = ["openai", "google", "kisski"]

    result: dict[ProviderType, list[str]] = {"openai": [], "google": [], "kisski": []}

    for name in providers:
        legacy_key = (
            os.getenv(OPENAI_API_KEY_ENV) if name == "openai" else
            os.getenv(GOOGLE_API_KEY_ENV) if name == "google" else
            get_kisski_api_key() if name == "kisski" else None
        )
        if legacy_key:
            result[name] = await _list_models(
                name, legacy_key, base_url=get_kisski_base_url() if name == "kisski" else None,
                text_generation_only=text_generation_only,
            )

    return result


async def list_available_model_details(
    provider: Optional[ProviderType] = None,
    *,
    credentials_by_provider: Mapping[ProviderType, Credentials] | _Unset = _OMITTED,
    text_generation_only: bool = False,
) -> dict[ProviderType, list[dict[str, Any]]]:
    """Listed model IDs with GTA's offline capability record, as JSON-ready entries.

    Each entry is ``{"name": model_id, "capabilities": {...}}``. Every listed model
    stays visible; unknown capabilities are None so callers can filter themselves.
    """
    listing = (
        await list_available_models(provider, text_generation_only=text_generation_only)
        if isinstance(credentials_by_provider, _Unset)
        else await list_available_models(
            provider, credentials_by_provider=credentials_by_provider,
            text_generation_only=text_generation_only,
        )
    )
    details: dict[ProviderType, list[dict[str, Any]]] = {}
    for name, model_ids in listing.items():
        details[name] = []
        for model_id in model_ids:
            record = asdict(get_static_model_capabilities(model_id, provider=name))
            del record["model_name"], record["provider"]
            details[name].append({"name": model_id, "capabilities": record})
    return details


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
