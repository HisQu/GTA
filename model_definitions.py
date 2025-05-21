from typing import List, Dict, Tuple, Literal

OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
GOOGLE_API_KEY_ENV = "GOOGLE_API_KEY"

# Full model names (as expected by APIs, Gemini names prefixed with 'models/')
_OPENAI_MODELS_FULL: Dict[str, str] = {
    "o3-mini-2025-01-31": "o3-mini-2025-01-31",
    "gpt-4o-2024-08-06": "gpt-4o-2024-08-06",
    "gpt-4.1-2025-04-14": "gpt-4.1-2025-04-14",
    "4.1-nano-latest": "4.1-nano-latest", # Assuming this is a valid OpenAI model name
}

_GEMINI_MODELS_FULL: Dict[str, str] = {
    "gemini-2.5-flash-preview-05-20": "models/gemini-2.5-flash-preview-05-20",
    "gemini-2.5-pro-preview-05-06": "models/gemini-2.5-pro-preview-05-06",
}

# Mappings from short names to full names
_SHORT_TO_FULL_OPENAI: Dict[str, str] = {
    "o3-mini": "o3-mini-2025-01-31",
    "o3-mini-latest": "o3-mini-2025-01-31",
    "gpt-4o": "gpt-4o-2024-08-06",
    "gpt-4.1": "gpt-4.1-2025-04-14",
    "4.1-nano": "4.1-nano-latest",
}

_SHORT_TO_FULL_GEMINI: Dict[str, str] = {
    "gemeni-2.5-flash": "models/gemini-2.5-flash-preview-05-20", # Note: 'gemeni' as of script date
    "gemeni-2.5-pro": "models/gemini-2.5-pro-preview-05-06",   # Note: 'gemeni' as of script date
    "gemini-2.5": "models/gemini-2.5-flash-preview-05-20",   # Note: 'cheap' 'gemini' as of script date
}

SUPPORTED_OPENAI_MODELS: List[str] = list(_OPENAI_MODELS_FULL.keys()) + list(_SHORT_TO_FULL_OPENAI.keys())
SUPPORTED_GEMINI_MODELS: List[str] = list(_GEMINI_MODELS_FULL.keys()) + list(_SHORT_TO_FULL_GEMINI.keys())

def resolve_model_api(model_name_or_short: str) -> Tuple[str, Literal["openai", "google"]]:
    """
    Resolves a model name (short or full) to its full API-specific name and determines the API type.

    Args:
        model_name_or_short (str): The model name (e.g., "gpt-4o", "gemeni-2.5-pro", "gpt-4o-2024-08-06").

    Returns:
        Tuple[str, Literal["openai", "google"]]: The full model name for the API and the API type.

    Raises:
        ValueError: If the model name is not supported.
    """
    if model_name_or_short in _OPENAI_MODELS_FULL:
        return _OPENAI_MODELS_FULL[model_name_or_short], "openai"
    if model_name_or_short in _SHORT_TO_FULL_OPENAI:
        return _OPENAI_MODELS_FULL[_SHORT_TO_FULL_OPENAI[model_name_or_short]], "openai"

    if model_name_or_short in _GEMINI_MODELS_FULL:
        return _GEMINI_MODELS_FULL[model_name_or_short], "google"
    if model_name_or_short in _SHORT_TO_FULL_GEMINI:
        # Correctly map to the Gemini full name which already includes 'models/'
        full_gemini_name_key = _SHORT_TO_FULL_GEMINI[model_name_or_short].replace("models/", "")
        return _GEMINI_MODELS_FULL[full_gemini_name_key], "google"

    raise ValueError(
        f"Unsupported model name: {model_name_or_short}.\n"
        f"Supported OpenAI models: {', '.join(SUPPORTED_OPENAI_MODELS)}\n"
        f"Supported Gemini models: {', '.join(SUPPORTED_GEMINI_MODELS)}"
    )