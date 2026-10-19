import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gta.completion import (
    CompletionLimiter,
    CompletionRequest,
    CompletionResponse,
    CompletionService,
    Credentials,
    InvalidRequestError,
    Message,
    MockAdapter,
    ProviderRequestTimeoutError,
    RateLimitedError,
    RetryPolicy,
    SessionState,
    ToolCall,
    UnavailableError,
)


def request():
    return CompletionRequest(
        provider="openai",
        model="model-1",
        messages=(Message(role="user", content="hello"),),
        connection_mode="mock",
    )


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_cap_and_native_tool_result(self):
        result = CompletionResponse(
            message=Message(
                role="assistant",
                tool_calls=(ToolCall(id="id", name="lookup", arguments={"q": "x"}),),
            )
        )
        adapter = MockAdapter([RateLimitedError(retry_after=0), result])
        service = CompletionService(adapter, policy=RetryPolicy(2, 1, 0, 0))
        self.assertEqual(await service.complete(request()), result)
        self.assertEqual(len(adapter.requests), 2)

        adapter = MockAdapter([RateLimitedError(retry_after=10), result])
        service = CompletionService(adapter, policy=RetryPolicy(2, 0.1, 0, 0.01))
        with self.assertRaises(RateLimitedError):
            await service.complete(request())
        self.assertEqual(len(adapter.requests), 1)

        adapter = MockAdapter([UnavailableError("brief outage"), result])
        service = CompletionService(adapter, policy=RetryPolicy(2, 0.2, 10, 0.001))
        self.assertEqual(await service.complete(request()), result)
        self.assertEqual(len(adapter.requests), 2)

        with self.assertRaises(ValueError):
            RetryPolicy(max_attempts=True)
        with self.assertRaises(ValueError):
            RetryPolicy(timeout_seconds=float("inf"))
        await service.close()
        self.assertTrue(adapter.closed)
        with self.assertRaises(RuntimeError):
            await service.complete(request())

        adapter = MockAdapter(
            [UnavailableError("offline"), UnavailableError("offline")]
        )
        service = CompletionService(adapter, policy=RetryPolicy(2, 1, 0, 0))
        with self.assertRaises(UnavailableError):
            await service.complete(request())
        self.assertEqual(len(adapter.requests), 2)

    async def test_deadline_includes_queue_and_releases_limiter(self):
        entered = asyncio.Event()
        release = asyncio.Event()

        class BlockingAdapter:
            async def complete(self, req, credentials):
                entered.set()
                await release.wait()
                return CompletionResponse(
                    message=Message(role="assistant", content="done")
                )

            async def close(self):
                pass

        limiter = CompletionLimiter(1)
        service = CompletionService(
            BlockingAdapter(), limiter=limiter, policy=RetryPolicy(1, 0.03, 0, 0)
        )
        first = asyncio.create_task(service.complete(request()))
        await entered.wait()
        with self.assertRaises(ProviderRequestTimeoutError):
            await service.complete(request())
        with self.assertRaises(ProviderRequestTimeoutError):
            await first
        release.set()
        # The released limiter admits the next call; a generous deadline keeps this
        # independent of Python 3.10's 15.6 ms monotonic clock on Windows.
        service.policy = RetryPolicy(1, 5, 0, 0)
        self.assertEqual((await service.complete(request())).message.content, "done")

    async def test_cancellation_releases_limiter(self):
        entered = asyncio.Event()

        class WaitingAdapter:
            async def complete(self, req, credentials):
                entered.set()
                await asyncio.Future()

            async def close(self):
                pass

        limiter = CompletionLimiter(1)
        service = CompletionService(
            WaitingAdapter(), limiter=limiter, policy=RetryPolicy(1, 1, 0, 0)
        )
        task = asyncio.create_task(service.complete(request()))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(limiter.semaphore("openai", "model-1")._value, 1)

    async def test_credential_isolation_across_shared_limiter(self):
        seen = []
        active = 0
        peak = 0

        class RecordingAdapter:
            async def complete(self, req, credentials):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                seen.append(credentials.api_key)
                try:
                    await asyncio.sleep(0.02)
                    return CompletionResponse(
                        message=Message(role="assistant", content="ok")
                    )
                finally:
                    active -= 1

            async def close(self):
                pass

        limiter = CompletionLimiter(1)
        service1 = CompletionService(RecordingAdapter(), limiter=limiter)
        service2 = CompletionService(RecordingAdapter(), limiter=limiter)
        await asyncio.gather(
            service1.complete(request(), Credentials("key-one")),
            service2.complete(request(), Credentials("key-two")),
        )
        self.assertEqual(set(seen), {"key-one", "key-two"})
        self.assertEqual(peak, 1)

    async def test_cancel_while_waiting_does_not_consume_permit(self):
        entered = asyncio.Event()
        release = asyncio.Event()

        class HoldingAdapter:
            async def complete(self, req, credentials):
                entered.set()
                await release.wait()
                return CompletionResponse(
                    message=Message(role="assistant", content="ok")
                )

            async def close(self):
                pass

        limiter = CompletionLimiter(1)
        service = CompletionService(
            HoldingAdapter(), limiter=limiter, policy=RetryPolicy(1, 1, 0, 0)
        )
        first = asyncio.create_task(service.complete(request()))
        await entered.wait()
        waiting = asyncio.create_task(service.complete(request()))
        await asyncio.sleep(0)
        waiting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting
        release.set()
        await first
        self.assertEqual((await service.complete(request())).message.content, "ok")
        self.assertEqual(limiter.semaphore("openai", "model-1")._value, 1)

    async def test_response_session_identity(self):
        bad_session = SessionState(
            version=1,
            provider="google",
            model="model-1",
            connection_mode="mock",
            data={},
        )
        adapter = MockAdapter(
            [
                CompletionResponse(
                    message=Message(role="assistant", content="ok"), session=bad_session
                )
            ]
        )
        service = CompletionService(adapter, policy=RetryPolicy(1, 1, 0, 0))
        with self.assertRaises(InvalidRequestError):
            await service.complete(request())
        self.assertEqual(len(adapter.requests), 1)

    async def test_response_message_state_identity(self):
        wrong_state = SessionState(
            version=1,
            provider="google",
            model="model-1",
            connection_mode="mock",
            data={"fragment": "opaque"},
        )
        adapter = MockAdapter(
            [
                CompletionResponse(
                    message=Message(
                        role="assistant", content="ok", provider_state=wrong_state
                    )
                )
            ]
        )
        service = CompletionService(adapter, policy=RetryPolicy(1, 1, 0, 0))
        with self.assertRaises(InvalidRequestError):
            await service.complete(request())


if __name__ == "__main__":
    unittest.main()
