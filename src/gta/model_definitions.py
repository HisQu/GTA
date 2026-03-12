from typing import Literal

OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
GOOGLE_API_KEY_ENV = "GOOGLE_API_KEY"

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
    
    # Gemini 3 Pro
    # Context: 1M Input / 64k Output. 
    # Cost: $2.00/1M (<200k), $4.00/1M (>200k) Input | $12.00/1M Output.
    # Capabilities: Agentic workflows, autonomous coding, complex multimodal reasoning.
    # Settings: Default temp 1.0. Supports thinking_level="high" (dynamic).
    "gemini-3-pro-preview": "models/gemini-3-pro-preview",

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
    "gemini-3.0-pro": "models/gemini-3-pro-preview",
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

# Exported lists for validation/UI
SUPPORTED_OPENAI_MODELS: list[str] = list(_OPENAI_MODELS_FULL.keys()) + list(_SHORT_TO_FULL_OPENAI.keys())
SUPPORTED_GEMINI_MODELS: list[str] = list(_GEMINI_MODELS_FULL.keys()) + list(_SHORT_TO_FULL_GEMINI.keys())

def resolve_model_api(model_name_or_short: str) -> tuple[str, Literal["openai", "google"]]:
    """
    Resolves a model name (short or full) to its full API-specific name and determines the API type.

    Args:
        model_name_or_short (str): The model name (e.g., "gpt5-pro", "gemini-flash").

    Returns:
        tuple[str, Literal["openai", "google"]]: The full model name for the API and the API type.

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

    raise ValueError(
        f"Unsupported model name: {model_name_or_short}.\n"
        f"Supported OpenAI models: {', '.join(SUPPORTED_OPENAI_MODELS)}\n"
        f"Supported Gemini models: {', '.join(SUPPORTED_GEMINI_MODELS)}"
    )
