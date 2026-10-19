import os
from typing import Literal, cast

OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
GOOGLE_API_KEY_ENV = "GOOGLE_API_KEY"
KISSKI_API_KEY_ENV = "KISSKI_API_KEY"
KISSKI_BASE_URL_ENV = "KISSKI_BASE_URL"
KISSKI_TIMEOUT_ENV = "KISSKI_TIMEOUT_SECONDS"
KISSKI_TEMPERATURE_ENV = "KISSKI_TEMPERATURE"
KISSKI_TOP_P_ENV = "KISSKI_TOP_P"
KISSKI_MAX_TOKENS_ENV = "KISSKI_MAX_TOKENS"
DEFAULT_KISSKI_BASE_URL = "https://chat-ai.academiccloud.de/v1"
DEFAULT_KISSKI_TIMEOUT_SECONDS = 360.0
DEFAULT_KISSKI_TEMPERATURE = 0.0

Provider = Literal["openai", "google", "kisski"]
VALID_PROVIDERS: tuple[Provider, ...] = ("openai", "google", "kisski")


def validate_provider(provider: str) -> Provider:
    """Validate and return a supported provider identifier.

    This is intentionally separate from model resolution so callers that only
    accept a provider selection do not need to invent a placeholder model ID.
    """
    if provider not in VALID_PROVIDERS:
        raise ValueError(f"Invalid provider: {provider}. Must be one of {VALID_PROVIDERS}")
    return cast(Provider, provider)


def get_kisski_api_key() -> str | None:
    """Return the KISSKI API key."""
    return os.getenv(KISSKI_API_KEY_ENV)


def get_kisski_base_url() -> str:
    """Return the KISSKI base URL."""
    return os.getenv(KISSKI_BASE_URL_ENV) or DEFAULT_KISSKI_BASE_URL


def get_kisski_timeout_seconds() -> float:
    """Return the KISSKI request timeout in seconds."""
    raw_value = os.getenv(KISSKI_TIMEOUT_ENV, "").strip()
    if not raw_value:
        return DEFAULT_KISSKI_TIMEOUT_SECONDS
    try:
        timeout = float(raw_value)
    except ValueError:
        return DEFAULT_KISSKI_TIMEOUT_SECONDS
    return timeout if timeout > 0 else DEFAULT_KISSKI_TIMEOUT_SECONDS


def _get_float_env(name: str) -> float | None:
    raw_value = os.getenv(name, "").strip()
    if not raw_value:
        return None
    try:
        return float(raw_value)
    except ValueError:
        return None


def _get_int_env(name: str) -> int | None:
    raw_value = os.getenv(name, "").strip()
    if not raw_value:
        return None
    try:
        value = int(raw_value)
    except ValueError:
        return None
    return value if value > 0 else None


_KISSKI_GENERATION_PARAMS: dict[str, dict[str, float | int]] = {
    "apertus-70b-instruct-2509": {"temperature": 0.3, "top_p": 0.9, "max_tokens": 10_000},
    "deepseek-v4-flash": {"temperature": 0.4, "top_p": 0.9, "max_tokens": 10_000},
    "devstral-2-123b-instruct-2512": {"temperature": 0.15, "top_p": 1.0, "max_tokens": 20_000},
    "gemma-4-31b-it": {"temperature": 1.0, "top_p": 0.95, "max_tokens": 10_000},
    "glm-4.7": {"temperature": 0.7, "top_p": 0.95, "max_tokens": 20_000},
    "medgemma-27b-it": {"temperature": 0.3, "top_p": 0.9, "max_tokens": 10_000},
    "meta-llama-3.1-8b-instruct": {"temperature": 0.3, "top_p": 0.9, "max_tokens": 10_000},
    "mistral-medium-3.5-128b": {"temperature": 0.08, "top_p": 1.0, "max_tokens": 20_000},
    "openai-gpt-oss-120b": {"temperature": 0.4, "top_p": 0.9, "max_tokens": 10_000},
    "qwen3-30b-a3b-instruct-2507": {"temperature": 0.7, "top_p": 0.8, "max_tokens": 16_384},
    "qwen3-coder-next": {"temperature": 0.7, "top_p": 0.8, "max_tokens": 65_536},
    "qwen3-omni-30b-a3b-instruct": {"temperature": 0.7, "top_p": 0.8, "max_tokens": 16_384},
    "qwen3.5-122b-a10b": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 25_600},
    "qwen3.5-397b-a17b": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 25_600},
    "qwen3.6-27b": {
        "temperature": 0.6,
        "top_p": 0.95,
        "min_p": 0.0,
        "top_k": 20,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "max_tokens": 25_600,
    },
    "qwen3.6-35b-a3b": {
        "temperature": 0.6,
        "top_p": 0.95,
        "min_p": 0.0,
        "top_k": 20,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "max_tokens": 25_600,
    },
}


def get_kisski_chat_completion_params(model_name: str) -> dict[str, object]:
    """
    Return OpenAI-compatible generation parameters for KISSKI calls.

    GTA is the owner of model execution, so this is the single place where
    KISSKI chat/assistant adapters derive model-call parameters. GTA owns the
    defaults; environment variables can override them for local experiments.
    """
    defaults = _KISSKI_GENERATION_PARAMS.get(model_name, {})
    params: dict[str, object] = {
        key: value
        for key, value in defaults.items()
        if key not in {"min_p", "top_k"}
    }
    provider_params = {
        key: defaults[key]
        for key in ("min_p", "top_k")
        if key in defaults
    }
    if provider_params:
        params["extra_body"] = provider_params

    temperature = _get_float_env(KISSKI_TEMPERATURE_ENV)
    if temperature is None:
        temperature = defaults.get("temperature", DEFAULT_KISSKI_TEMPERATURE)
    params["temperature"] = float(temperature)

    top_p = _get_float_env(KISSKI_TOP_P_ENV)
    if top_p is None:
        top_p = defaults.get("top_p")
    if top_p is not None:
        params["top_p"] = float(top_p)

    max_tokens = _get_int_env(KISSKI_MAX_TOKENS_ENV)
    if max_tokens is None:
        max_tokens = defaults.get("max_tokens")
    if max_tokens is not None:
        params["max_tokens"] = int(max_tokens)

    return params


def resolve_model_api(model: str, provider: str) -> tuple[str, Provider]:
    """
    Validate the provider and return the raw model ID unchanged.

    Args:
        model: The user selected model from UI.
        provider: The provider of the model from UI.
        
    Returns:
        A tuple of (model, provider), without static model validation.
        
    Errors:
        Raises ValueError if the provider does not belong to the supported providers.
    """
    provider = validate_provider(provider)

    if provider == "google" and model.startswith("gemini-"):
        model = f"models/{model}"
    return model, provider
