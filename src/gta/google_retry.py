from __future__ import annotations

import logging

from google.genai.errors import ClientError, ServerError

logger = logging.getLogger(__name__)


def giveup_gemini(exc: Exception) -> bool:
    """Return ``True`` to stop retrying (i.e. the error is not transient)."""
    if isinstance(exc, ServerError):
        return False
    if isinstance(exc, ClientError):
        return exc.code != 429

    msg = str(exc).lower()
    retryable_patterns = (
        "503",
        "service unavailable",
        "unavailable",
        "429",
        "resource has been exhausted",
        "quota exceeded",
        "rate limit",
    )
    return not any(k in msg for k in retryable_patterns)


def log_gemini_backoff(details: dict) -> None:
    logger.warning(
        "Gemini transient error (attempt %d, %.1fs elapsed): %s - retrying in %.1fs",
        details["tries"],
        details["elapsed"],
        details.get("exception"),
        details["wait"],
    )
