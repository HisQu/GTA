"""Tell exhausted credits or quota apart from a passing rate limit, per provider.

Only documented error codes, types, statuses and headers are read. Message text is
consulted only where a provider documents no code for the case (Anthropic's spend
limits, Gemini billing preconditions); it never leaves this module.

Sources: OpenAI https://developers.openai.com/api/docs/guides/error-codes;
Anthropic https://platform.claude.com/docs/en/api/errors; Gemini
https://ai.google.dev/gemini-api/docs/troubleshooting and the google.rpc
QuotaFailure/RetryInfo error details; KISSKI (GWDG SAIA, Kong gateway)
https://docs.hpc.gwdg.de/services/ai-services/saia/index.html.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from ..errors import InsufficientCreditsError

OPENAI_CREDIT_CODES = frozenset({
    "insufficient_quota", "credit_balance_exhausted", "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded", "organization_usage_limit_exceeded",
})
_ANTHROPIC_SPEND_TEXT = ("credit balance", "spend limit")
_GOOGLE_DURATION = re.compile(r"^(?P<seconds>\d+(?:\.\d+)?)s$")


def _header(error: Exception, name: str) -> str | None:
    """One response header; SDK header maps are case-insensitive."""
    headers: Any = getattr(getattr(error, "response", None), "headers", None)
    value = headers.get(name) if headers is not None and hasattr(headers, "get") else None
    return value if isinstance(value, str) else None


def _seconds(value: str | None) -> float | None:
    try:
        seconds = float(value) if value is not None else None
    except ValueError:
        return None
    return max(0.0, seconds) if seconds is not None and math.isfinite(seconds) else None


def _inner_error(body: object) -> Mapping[str, Any]:
    if not isinstance(body, Mapping):
        return {}
    inner = body.get("error", body)
    return inner if isinstance(inner, Mapping) else {}


def _google_details(error: Exception) -> tuple[str | None, list[Mapping[str, Any]], str]:
    inner = _inner_error(getattr(error, "details", None))
    details = inner.get("details")
    entries = [entry for entry in details if isinstance(entry, Mapping)] if isinstance(details, list) else []
    message = inner.get("message")
    status = inner.get("status") or getattr(error, "status", None)
    return (status if isinstance(status, str) else None), entries, (message if isinstance(message, str) else "")


def google_retry_delay(error: Exception) -> float | None:
    """RetryInfo.retryDelay such as ``"37s"``, if Gemini sent one."""
    _, entries, _ = _google_details(error)
    for entry in entries:
        if str(entry.get("@type", "")).endswith("google.rpc.RetryInfo"):
            match = _GOOGLE_DURATION.match(str(entry.get("retryDelay", "")))
            if match:
                return float(match["seconds"])
    return None


def kisski_reset(error: Exception) -> float | None:
    """Kong's ``ratelimit-reset``: seconds until the exhausted window resets."""
    return _seconds(_header(error, "ratelimit-reset"))


def credit_exhaustion(provider: str, error: Exception, status: int | None) -> InsufficientCreditsError | None:
    """The typed failure when the route has run out of credits or quota, else None."""
    if provider == "openai":
        code, kind = getattr(error, "code", None), getattr(error, "type", None)
        body = _inner_error(getattr(error, "body", None))
        codes = {code, kind, body.get("code"), body.get("type")}
        if status == 429 and codes & OPENAI_CREDIT_CODES:
            return InsufficientCreditsError()
    elif provider == "anthropic":
        inner = _inner_error(getattr(error, "body", None))
        message = str(inner.get("message", "")).lower()
        if status == 402 or inner.get("type") == "billing_error":
            return InsufficientCreditsError()
        if status == 400 and any(text in message for text in _ANTHROPIC_SPEND_TEXT):
            return InsufficientCreditsError()
        # A tier spend cap is the 429 documented without retry-after.
        if status == 429 and _header(error, "retry-after") is None:
            return InsufficientCreditsError()
    elif provider == "google":
        google_status, entries, message = _google_details(error)
        if status == 402:
            return InsufficientCreditsError()
        if google_status == "FAILED_PRECONDITION" and "billing" in message.lower():
            return InsufficientCreditsError()
        if status == 429:
            for entry in entries:
                if not str(entry.get("@type", "")).endswith("google.rpc.QuotaFailure"):
                    continue
                violations = entry.get("violations")
                for violation in violations if isinstance(violations, list) else ():
                    quota = str(violation.get("quotaId", "")) if isinstance(violation, Mapping) else ""
                    if "PerDay" in quota:
                        return InsufficientCreditsError(retry_after=google_retry_delay(error))
    elif provider == "kisski" and status == 429:
        for window in ("day", "month"):
            if _header(error, f"x-ratelimit-remaining-{window}") == "0":
                return InsufficientCreditsError(retry_after=kisski_reset(error))
    return None


def provider_retry_after(provider: str, error: Exception) -> float | None:
    """A provider-specific wait for a plain rate limit, beyond ``retry-after``."""
    if provider == "google":
        return google_retry_delay(error)
    if provider == "kisski":
        return kisski_reset(error)
    return None
