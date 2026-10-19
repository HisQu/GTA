"""Each provider's model listing, as reported: identities, and limits where given.

OpenAI and KISSKI list identities only. Anthropic lists input and output limits
and thinking support; Gemini lists limits and a thinking flag. The digest covers
everything reported, so a changed limit counts as a changed listing.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from typing import Any

from pydantic import Field

from gta.model_definitions import DEFAULT_KISSKI_BASE_URL

from ..errors import GTAProviderError, InvalidRequestError
from ..models import ContractModel
from ..providers._common import close_provider_client, translate_error
from ..service import Credentials

LISTING_TIMEOUT_SECONDS = 60.0


class ListedModel(ContractModel):
    id: str = Field(min_length=1)
    display_name: str | None = None
    context_window_tokens: int | None = Field(default=None, ge=1)
    max_output_tokens: int | None = Field(default=None, ge=1)
    thinking: bool | None = None


class ModelListing(ContractModel):
    models: tuple[ListedModel, ...]
    digest: str = Field(pattern=r"^[0-9a-f]{64}$")


def listing_of(models: list[ListedModel]) -> ModelListing:
    ordered = tuple(sorted(models, key=lambda model: model.id))
    payload = json.dumps([model.to_dict() for model in ordered], sort_keys=True,
                         separators=(",", ":"), ensure_ascii=False)
    return ModelListing(models=ordered, digest=hashlib.sha256(payload.encode()).hexdigest())


def _positive(value: object) -> int | None:
    return value if type(value) is int and value > 0 else None


def default_listing_client(provider: str) -> Callable[..., Any]:
    """The same SDK client factories the API adapters use."""
    from ..providers import (
        anthropic_api,
        gemini_api,
        openai_compatible,
        openai_responses,
    )

    factories: dict[str, Callable[..., Any]] = {
        "openai": openai_responses._default_client,
        "kisski": openai_compatible._default_client,
        "anthropic": anthropic_api._default_client,
        "google": gemini_api._default_client,
    }
    if provider not in factories:
        raise InvalidRequestError(f"No model listing for provider {provider!r}")
    return factories[provider]


async def _openai_style(client: Any) -> list[ListedModel]:
    return [ListedModel(id=str(item.id)) async for item in client.models.list() if getattr(item, "id", None)]


async def _anthropic(client: Any) -> list[ListedModel]:
    models: list[ListedModel] = []
    async for item in client.models.list():
        thinking = getattr(getattr(getattr(item, "capabilities", None), "thinking", None), "supported", None)
        models.append(ListedModel(
            id=str(item.id), display_name=getattr(item, "display_name", None),
            context_window_tokens=_positive(getattr(item, "max_input_tokens", None)),
            max_output_tokens=_positive(getattr(item, "max_tokens", None)),
            thinking=thinking if isinstance(thinking, bool) else None,
        ))
    return models


async def _gemini(client: Any) -> list[ListedModel]:
    models: list[ListedModel] = []
    async for item in await client.aio.models.list():
        if not getattr(item, "name", None):
            continue
        thinking = getattr(item, "thinking", None)
        models.append(ListedModel(
            id=str(item.name), display_name=getattr(item, "display_name", None),
            context_window_tokens=_positive(getattr(item, "input_token_limit", None)),
            max_output_tokens=_positive(getattr(item, "output_token_limit", None)),
            thinking=thinking if isinstance(thinking, bool) else None,
        ))
    return models


async def list_models(
    provider: str, credentials: Credentials, *, client_factory: Callable[..., Any] | None = None,
) -> ModelListing:
    """One listing request through the provider's SDK; failures are typed and sanitized."""
    if not credentials.api_key or not credentials.api_key.strip():
        from ..errors import AuthenticationError

        raise AuthenticationError("API credential required")
    factory = client_factory or default_listing_client(provider)
    client = None
    try:
        if provider == "google":
            from google.genai import types

            client = factory(api_key=credentials.api_key, http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
                timeout=int(LISTING_TIMEOUT_SECONDS * 1000)))
            models = await asyncio.wait_for(_gemini(client), LISTING_TIMEOUT_SECONDS)
        else:
            arguments: dict[str, Any] = {"api_key": credentials.api_key, "max_retries": 0,
                                         "timeout": LISTING_TIMEOUT_SECONDS}
            if provider == "kisski":
                arguments["base_url"] = credentials.base_url or DEFAULT_KISSKI_BASE_URL
            client = factory(**arguments)
            read = _anthropic if provider == "anthropic" else _openai_style
            models = await asyncio.wait_for(read(client), LISTING_TIMEOUT_SECONDS)
        return listing_of(models)
    except Exception as error:
        if isinstance(error, GTAProviderError):
            raise
        raise translate_error(error, provider=provider, model="",
                              timeout_seconds=LISTING_TIMEOUT_SECONDS) from None
    finally:
        if client is not None:
            await close_provider_client(client, google=provider == "google")


__all__ = ["ListedModel", "ModelListing", "default_listing_client", "list_models", "listing_of"]
