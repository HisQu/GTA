"""Provider error shapes for exhausted credits or quota versus a passing rate limit."""

from __future__ import annotations

import unittest
from types import SimpleNamespace as NS
from typing import Any

from gta.completion import (
    CompletionRequest,
    CompletionResponse,
    CompletionService,
    InsufficientCreditsError,
    Message,
    MockAdapter,
    RateLimitedError,
    RetryPolicy,
)
from gta.completion.providers._common import translate_error


def sdk_error(status: int, *, body: Any = None, headers: dict[str, str] | None = None,
              **attributes: Any) -> Exception:
    error = type("SDKStatusError", (Exception,), {})("provider text that must not leak")
    error.status_code = status  # type: ignore[attr-defined]
    error.body = body  # type: ignore[attr-defined]
    error.response = NS(headers=headers or {})  # type: ignore[attr-defined]
    for name, value in attributes.items():
        setattr(error, name, value)
    return error


def translate(provider: str, error: Exception) -> Exception:
    return translate_error(error, provider=provider, model="m", timeout_seconds=1)


def google_error(status: int, google_status: str, message: str = "", details: list[Any] | None = None) -> Exception:
    error = type("ClientError", (Exception,), {})("secret")
    error.code = status  # type: ignore[attr-defined]
    error.status = google_status  # type: ignore[attr-defined]
    error.details = {"error": {"code": status, "status": google_status, "message": message,  # type: ignore[attr-defined]
                               "details": details or []}}
    error.response = NS(headers={})  # type: ignore[attr-defined]
    return error


class CreditClassificationTests(unittest.TestCase):
    def test_openai_quota_codes_versus_rate_limit(self) -> None:
        for code in ("insufficient_quota", "credit_balance_exhausted", "project_spend_limit_exceeded"):
            with self.subTest(code=code):
                error = sdk_error(429, body={"code": code, "type": "insufficient_quota"}, code=code)
                self.assertIsInstance(translate("openai", error), InsufficientCreditsError)
        limited = translate("openai", sdk_error(429, body={"code": None}, headers={"retry-after": "3"}))
        self.assertIsInstance(limited, RateLimitedError)
        self.assertEqual(limited.retry_after, 3)

    def test_anthropic_billing_spend_limit_and_spend_cap(self) -> None:
        billing = sdk_error(402, body={"type": "error", "error": {"type": "billing_error", "message": "x"}})
        spend = sdk_error(400, body={"type": "error", "error": {
            "type": "invalid_request_error", "message": "Your credit balance is too low"}})
        cap = sdk_error(429, body={"type": "error", "error": {"type": "rate_limit_error", "message": "x"}})
        for error in (billing, spend, cap):
            self.assertIsInstance(translate("anthropic", error), InsufficientCreditsError)
        rate = sdk_error(429, body={"type": "error", "error": {"type": "rate_limit_error"}},
                         headers={"retry-after": "12"})
        self.assertIsInstance(translate("anthropic", rate), RateLimitedError)

    def test_gemini_prepay_billing_daily_quota_and_minute_rate(self) -> None:
        retry = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"}

        def quota(quota_id: str) -> dict[str, Any]:
            return {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": quota_id}]}

        self.assertIsInstance(translate("google", google_error(402, "PAYMENT_REQUIRED")), InsufficientCreditsError)
        billing = google_error(400, "FAILED_PRECONDITION", "Please enable billing for this project")
        self.assertIsInstance(translate("google", billing), InsufficientCreditsError)
        daily = translate("google", google_error(429, "RESOURCE_EXHAUSTED", "", [
            quota("GenerateRequestsPerDayPerProjectPerModel-FreeTier"), retry]))
        self.assertIsInstance(daily, InsufficientCreditsError)
        self.assertEqual(daily.retry_after, 37)
        minute = translate("google", google_error(429, "RESOURCE_EXHAUSTED", "", [
            quota("GenerateRequestsPerMinutePerProjectPerModel"), retry]))
        self.assertIsInstance(minute, RateLimitedError)
        self.assertEqual(minute.retry_after, 37)

    def test_kisski_daily_or_monthly_quota_versus_minute_limit(self) -> None:
        monthly = translate("kisski", sdk_error(429, headers={
            "x-ratelimit-remaining-month": "0", "x-ratelimit-remaining-minute": "4", "ratelimit-reset": "3600"}))
        self.assertIsInstance(monthly, InsufficientCreditsError)
        self.assertEqual(monthly.retry_after, 3600)
        minute = translate("kisski", sdk_error(429, headers={
            "x-ratelimit-remaining-minute": "0", "x-ratelimit-remaining-day": "120", "ratelimit-reset": "20"}))
        self.assertIsInstance(minute, RateLimitedError)
        self.assertEqual(minute.retry_after, 20)

    def test_no_provider_text_reaches_the_error(self) -> None:
        error = translate("openai", sdk_error(429, body={"code": "insufficient_quota"}, code="insufficient_quota"))
        self.assertNotIn("must not leak", str(error))


class CreditRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_exhausted_credits_are_never_retried(self) -> None:
        adapter = MockAdapter([InsufficientCreditsError(),
                               CompletionResponse(message=Message(role="assistant", content="ok"))])
        request = CompletionRequest(provider="fixture", model="m", connection_mode="mock",
                                    messages=(Message(role="user", content="hi"),))
        with self.assertRaises(InsufficientCreditsError):
            await CompletionService(adapter, policy=RetryPolicy(3, 5, 0, 0)).complete(request)
        self.assertEqual(len(adapter.requests), 1)


if __name__ == "__main__":
    unittest.main()
