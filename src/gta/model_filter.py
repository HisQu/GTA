"""Conservative discovery filter for ordinary text-generation workflows.

An unrecognized ID remains a candidate, not a guarantee that a provider endpoint
will accept it. The provider model ID is never rewritten for request routing.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from typing import NamedTuple


def _family(value: str, family: str) -> bool:
    """Match a complete leading model family, not a substring of a label."""
    return value == family or value.startswith(family + "-")


def _openai_base(model_id: str) -> str:
    # Fine-tune IDs are ft:<base>:<owner>:<label>:<id>. Owner/label text is
    # user-defined and must not influence modality classification.
    return model_id.split(":", 2)[1] if model_id.startswith("ft:") and ":" in model_id[3:] else model_id


def is_text_generation_candidate(
    model_id: str, provider: str, *, supported_actions: Collection[str] | None = None,
) -> bool:
    """Exclude known non-text or endpoint-incompatible model families.

    Missing provider metadata is intentionally inconclusive. This is discovery
    guidance rather than an endpoint compatibility certificate.
    """
    if not model_id:
        return False
    name = model_id.lower()
    if provider == "openai":
        base = _openai_base(name)
        if any(_family(base, family) for family in (
            "text-embedding", "omni-moderation", "text-moderation",
            "tts", "whisper", "sora", "dall-e", "gpt-image", "chatgpt-image",
            "computer-use", "text-davinci", "text-curie", "text-babbage",
            "text-ada", "text-search", "text-similarity", "code-search",
            "code-davinci", "code-cushman", "ada", "babbage", "curie",
            "davinci",
        )):
            return False
        if re.search(r"(?:^|-)deep-research(?:-|$)", base):
            return False
        if re.search(r"(?:^|-)(?:realtime|audio|transcribe|transcription|tts|image)(?:-|$)", base):
            return False
        if re.search(r"(?:^|-)instruct(?:-|$)", base) and base.startswith("gpt-3.5-turbo"):
            return False
    elif provider == "kisski":
        # Namespaced open models commonly use org/model. Inspect the model
        # family, not the arbitrary organization segment.
        base = name.rsplit("/", 1)[-1]
        if any(_family(base, family) for family in (
            "e5", "bge", "gte", "nomic-embed", "jina-embeddings",
            "multilingual-e5", "text-embedding", "embedding", "embed",
            "rerank", "reranker", "bge-reranker", "jina-reranker",
            "flux", "stable-diffusion", "sdxl", "qwen-image", "whisper",
            "tts", "sora", "dall-e", "gpt-image", "omni-moderation",
            "text-moderation", "computer-use",
        )):
            return False
        if re.search(r"(?:^|-)(?:embedding|rerank|reranker|audio|image|tts|transcribe|realtime)(?:-|$)", base):
            return False
    elif provider == "google":
        base = name.rsplit("/", 1)[-1]
        if any(_family(base, family) for family in (
            "embedding", "text-embedding", "gemini-embedding", "imagen",
            "veo", "lyria", "aqa", "gemini-tts",
        )):
            return False
        if re.search(r"(?:^|-)(?:image|tts|audio|speech)(?:-|$)", base):
            return False
        if supported_actions is not None and not _generates_content(supported_actions):
            return False
    return True


def _generates_content(supported_actions: Collection[str]) -> bool:
    return any(
        str(action).replace("_", "").lower() == "generatecontent"
        for action in supported_actions
    )


class ModelModalities(NamedTuple):
    """GTA's conservative reading of a model ID; None means not established."""

    supports_chat: bool | None
    supports_image_generation: bool | None
    supports_audio: bool | None


_IMAGE_FAMILY = re.compile(r"(?:^|[-/])(?:image|imagen|dall-e|gpt-image|flux|sora|veo)(?:[-.]|$)")
_AUDIO_FAMILY = re.compile(r"(?:^|[-/])(?:audio|realtime|tts|transcribe|whisper|speech)(?:[-.]|$)")


def model_modalities(
    model_id: str, provider: str, *, supported_actions: Collection[str] | None = None,
    known_text_model: bool = False,
) -> ModelModalities:
    """Chat, image and audio support as far as the ID and provider metadata show.

    Known non-text families are not chat models. A chat model is confirmed only by
    provider metadata (Gemini ``generateContent``) or GTA's own model table.
    """
    name = model_id.lower()
    image = True if _IMAGE_FAMILY.search(name) else None
    audio = True if _AUDIO_FAMILY.search(name) else None
    if not is_text_generation_candidate(model_id, provider, supported_actions=supported_actions):
        return ModelModalities(False, image, audio)
    confirmed = known_text_model or (
        supported_actions is not None and _generates_content(supported_actions)
    )
    return ModelModalities(True if confirmed else None, image, audio)
