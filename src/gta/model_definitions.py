import os
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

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

# -----------------------------------------------------------------------------
# FULL MODEL IDs (Official API Identifiers)
# -----------------------------------------------------------------------------
_OPENAI_MODELS_FULL: dict[str, str] = {
    # --- Legacy / Stable ---
    "o3-mini": "o3-mini",               # High-speed reasoning. Cost-effective for logic.
    "gpt-4o": "gpt-4o",                 # Reliable previous-gen flagship. Balanced performance.

    # --- GPT-5 Family ---
    # Newest stable generation.
    "gpt-5.4": "gpt-5.4",
    "gpt-5.4-pro": "gpt-5.4-pro",
    "gpt-5.3-chat-latest": "gpt-5.3-chat-latest",

    # --- GPT-5 Family (5.2 Series) ---
    # The "Unified System": Combines smart fast response, deep reasoning (Thinking), 
    # and a real-time router.
    
    # GPT-5 Pro
    # Replaces o3-Pro. Uses scaled parallel compute at test time.
    # Capabilities: SOTA on GPQA (PhD Science), Math (94.6% AIME), & Health.
    # Behavior: Thinks significantly longer for comprehensive, expert-level answers.
    # Best for: Complex scientific reasoning, advanced coding architecture, difficult math.
    "gpt-5.2-pro": "gpt-5.2-pro",

    # GPT-5 (Standard)
    # The default workhorse. Greatly reduced hallucinations (~45% less than 4o).
    # Capabilities: 
    #   - Coding: Complex frontend generation, large repo debugging.
    #   - Writing: High literary depth, handles structural ambiguity (poems).
    #   - Health: Active thinking partner, top HealthBench scores.
    # Behavior: "Safe Completions" (helpful within bounds), reduced flattery/emojis.
    "gpt-5.2": "gpt-5.2",
    
    # Auto-updating pointer to the newest 5.2 iteration.
    "gpt-5.2-chat-latest": "gpt-5.2-chat-latest",

    # --- GPT-5 Specialized ---
    # Coding specialist. Optimized for software development & technical docs.
    # Accessible via Codex CLI workflows.
    "gpt-5.3-codex": "gpt-5.3-codex",
    "gpt-5.2-codex": "gpt-5.2-codex",
    "gpt-5.1-codex": "gpt-5.1-codex",
    
    # --- GPT-5 Efficiency ---
    # GPT-5 Mini
    # "Smaller, faster, highly capable."
    # Use case: High throughput tasks, summaries, fallback for free tier limits.
    "gpt-5-mini": "gpt-5-mini",
    
    # GPT-5 Nano
    # Ultra-Low Cost/Latency. Simple classification/extraction.
    "gpt-5-nano": "gpt-5-nano",
}

_GEMINI_MODELS_FULL: dict[str, str] = {
    # --- Gemini 3 Family (Preview - Jan 2025 Knowledge Cutoff) ---
    
    # Gemini 3 Flash
    # Context: 1M Input / 64k Output.
    # Cost: $0.50/1M Input | $3.00/1M Output.
    # Capabilities: Pro-level intelligence at high speed. 
    # Settings: Supports thinking_level="minimal" for lowest latency.
    "gemini-3-flash-preview": "models/gemini-3-flash-preview",

    # Gemini 3.1 Pro Preview
    "gemini-3.1-pro-preview": "models/gemini-3.1-pro-preview",

    # Gemini 3.1 Flash-Lite Preview
    "gemini-3.1-flash-lite-preview": "models/gemini-3.1-flash-lite-preview",

    # Gemini 3 Pro Image (Nano Banana Pro)
    # Context: 65k Input / 32k Output.
    # Cost: $2.00/1M Text Input | ~$0.134 per Image Output.
    # Capabilities: State-of-the-art image generation & editing via prompts.
    "gemini-3-pro-image-preview": "models/gemini-3-pro-image-preview",

    # --- Legacy Gemini 2.5 ---
    "gemini-2.5-flash": "models/gemini-2.5-flash",
    "gemini-2.5-pro": "models/gemini-2.5-pro",
    "gemini-2.5-flash-lite": "models/gemini-2.5-flash-lite",

    # --- Rolling "latest" endpoints ---
    "gemini-pro-latest": "models/gemini-pro-latest",
    "gemini-flash-latest": "models/gemini-flash-latest",
    "gemini-flash-lite-latest": "models/gemini-flash-lite-latest",
}

_KISSKI_MODELS_FULL: dict[str, str] = {
    "apertus-70b-instruct-2509": "apertus-70b-instruct-2509",
    "deepseek-v4-flash": "deepseek-v4-flash",
    "devstral-2-123b-instruct-2512": "devstral-2-123b-instruct-2512",
    "gemma-4-31b-it": "gemma-4-31b-it",
    "glm-4.7": "glm-4.7",
    "gpt-oss-120b": "openai-gpt-oss-120b",
    "medgemma-27b-it": "medgemma-27b-it",
    "meta-llama-3.1-8b-instruct": "meta-llama-3.1-8b-instruct",
    "mistral-medium-3.5-128b": "mistral-medium-3.5-128b",
    "qwen3-30b-a3b-instruct-2507": "qwen3-30b-a3b-instruct-2507",
    "qwen3-coder-next": "qwen3-coder-next",
    "qwen3-omni-30b-a3b-instruct": "qwen3-omni-30b-a3b-instruct",
    "qwen3.5-122b-a10b": "qwen3.5-122b-a10b",
    "qwen3.5-397b-a17b": "qwen3.5-397b-a17b",
    "qwen3.6-27b": "qwen3.6-27b",
    "qwen3.6-35b-a3b": "qwen3.6-35b-a3b",
}

_CODEX_MODELS_FULL: dict[str, str] = {
    "Harness-GPT-5.6-Terra": "gpt-5.6-terra",
    "Harness-GPT-6.1-Sol": "gpt-6.1-sol",
}
# -----------------------------------------------------------------------------
# SHORT NAMES / ALIASES
# (Maps easy-to-remember names to the official full IDs above)
# -----------------------------------------------------------------------------
_SHORT_TO_FULL_OPENAI: dict[str, str] = {
    # GPT-5 Aliases
    "gpt5-pro": "gpt-5.4-pro",
    "gpt5": "gpt-5.4",
    "gpt5-latest": "gpt-5.4",
    
    "codex": "gpt-5.3-codex",
    
    "gpt5-mini": "gpt-5-mini",
    "gpt5-nano": "gpt-5-nano",
    
    # Legacy Aliases
    "o3": "o3-mini",
    "gpt4o": "gpt-4o",
}

_SHORT_TO_FULL_GEMINI: dict[str, str] = {
    # Exact versions requested in tests
    "gemini-3.0-flash": "models/gemini-3-flash-preview",
    "gemini-3.1-pro": "models/gemini-3.1-pro-preview",
    "gemini-3.1-flash-light": "models/gemini-3.1-flash-lite-preview",
    "gemini-3.1-flash-lite": "models/gemini-3.1-flash-lite-preview",

    # Defaults point to rolling latest endpoints for easier upgrades.
    "gemini-pro": "models/gemini-pro-latest",
    "gemini-flash": "models/gemini-flash-latest",
    "gemini-flash-light": "models/gemini-flash-lite-latest",
    "gemini-image": "models/gemini-3-pro-image-preview",
    "nano-banana": "models/gemini-3-pro-image-preview", 
    
    # Explicit Legacy
    "gemini-2.5-flash": "models/gemini-2.5-flash", 
    "gemini-2.5-pro": "models/gemini-2.5-pro",   
}

_SHORT_TO_FULL_KISSKI: dict[str, str] = {
    "kisski": "qwen3.6-35b-a3b",
    "kisski-default": "qwen3.6-35b-a3b",
    "kisski-qwen": "qwen3.6-35b-a3b",
    "kisski-llama": "meta-llama-3.1-8b-instruct",
    "kisski-llama-3.1-8b": "meta-llama-3.1-8b-instruct",
    "kisski-coder": "qwen3-coder-next",
}

# Exported lists for validation/UI
SUPPORTED_OPENAI_MODELS: list[str] = list(_OPENAI_MODELS_FULL.keys()) + list(_SHORT_TO_FULL_OPENAI.keys())
SUPPORTED_GEMINI_MODELS: list[str] = list(_GEMINI_MODELS_FULL.keys()) + list(_SHORT_TO_FULL_GEMINI.keys())
SUPPORTED_KISSKI_MODELS: list[str] = list(_KISSKI_MODELS_FULL.keys()) + list(_SHORT_TO_FULL_KISSKI.keys())
SUPPORTED_CODEX_MODELS: list[str] = list(_CODEX_MODELS_FULL.keys())

def resolve_model_api(model_name_or_short: str) -> tuple[str, Literal["openai", "google", "kisski", "codex-cli"]]:
    """
    Resolves a model name (short or full) to its full API-specific name and determines the API type.

    Args:
        model_name_or_short (str): The model name (e.g., "gpt5-pro", "gemini-flash").

    Returns:
        tuple[str, Literal["openai", "google", "kisski", "codex-cli"]]: The full model name for the API and the API type.

    Raises:
        ValueError: If the model name is not supported.
    """
    # 1. Check OpenAI Full IDs
    if model_name_or_short in _OPENAI_MODELS_FULL:
        return _OPENAI_MODELS_FULL[model_name_or_short], "openai"
    
    # 2. Check OpenAI Short Aliases
    if model_name_or_short in _SHORT_TO_FULL_OPENAI:
        full_id = _SHORT_TO_FULL_OPENAI[model_name_or_short]
        return _OPENAI_MODELS_FULL[full_id], "openai"

    # 3. Check Gemini Full IDs
    if model_name_or_short in _GEMINI_MODELS_FULL:
        return _GEMINI_MODELS_FULL[model_name_or_short], "google"
        
    # 4. Check Gemini Short Aliases
    if model_name_or_short in _SHORT_TO_FULL_GEMINI:
        full_api_string = _SHORT_TO_FULL_GEMINI[model_name_or_short]
        return full_api_string, "google"

    # 5. Fallback for raw "models/" input on Gemini
    if model_name_or_short.startswith("models/"):
        # Check if it exists in the values of our full dict
        if model_name_or_short in _GEMINI_MODELS_FULL.values():
            return model_name_or_short, "google"

    # 6. Check KISSKI model IDs and aliases
    if model_name_or_short in _KISSKI_MODELS_FULL:
        return _KISSKI_MODELS_FULL[model_name_or_short], "kisski"

    if model_name_or_short in _SHORT_TO_FULL_KISSKI:
        full_id = _SHORT_TO_FULL_KISSKI[model_name_or_short]
        return _KISSKI_MODELS_FULL[full_id], "kisski"

    # 6. Check Codex model IDs and aliases
    if model_name_or_short in _CODEX_MODELS_FULL:
        return _CODEX_MODELS_FULL[model_name_or_short], "codex-cli"

    raise ValueError(
        f"Unsupported model name: {model_name_or_short}.\n"
        f"Supported OpenAI models: {', '.join(SUPPORTED_OPENAI_MODELS)}\n"
        f"Supported Gemini models: {', '.join(SUPPORTED_GEMINI_MODELS)}\n"
        f"Supported KISSKI models: {', '.join(SUPPORTED_KISSKI_MODELS)}\n"
        f"Supported Codex models: {', '.join(SUPPORTED_CODEX_MODELS)}"
    )
