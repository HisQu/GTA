"""Run one completion stream in its own task and relay its events to the caller.

Provider SDK streams must be opened, read and closed in one task (their HTTP
clients use task-bound cancel scopes). The producer task owns the provider stream,
the limiter slot, retries and deadlines; the caller only reads relayed events. A
deadline therefore never cancels the caller's own code, and closing or cancelling
the caller's stream cancels the producer, which closes the provider stream.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from types import TracebackType
from typing import Generic, TypeVar

EventT = TypeVar("EventT")


class CancelAfter:
    """Cancel the current task at ``when`` (loop time) and raise TimeoutError instead.

    Python 3.10 has no ``asyncio.timeout``; this is the same mechanism for one task.
    """

    def __init__(self, when: float | None) -> None:
        self.when = when
        self.fired = False
        self._handle: asyncio.TimerHandle | None = None
        self._task: asyncio.Task[object] | None = None

    def __enter__(self) -> CancelAfter:
        if self.when is not None:
            self._task = asyncio.current_task()
            if self._task is None:
                raise RuntimeError("CancelAfter requires a running task")
            self._handle = asyncio.get_running_loop().call_at(self.when, self._fire)
        return self

    def _fire(self) -> None:
        self.fired = True
        assert self._task is not None
        self._task.cancel()

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._handle is not None:
            self._handle.cancel()
        if self.fired and kind is not None and issubclass(kind, asyncio.CancelledError):
            uncancel = getattr(self._task, "uncancel", None)
            if uncancel is not None:  # Python 3.11+
                uncancel()
            raise TimeoutError from error


class _Finished:
    pass


class _Failed:
    def __init__(self, error: BaseException) -> None:
        self.error = error


class RelayedStream(Generic[EventT]):
    """The caller's side of a producer task; iterate it, then close it."""

    def __init__(self, produce: Callable[[Callable[[EventT], Awaitable[None]]], Awaitable[None]]) -> None:
        self._produce = produce
        # One slot: the producer waits while the caller handles the previous event.
        self._queue: asyncio.Queue[EventT | _Finished | _Failed] = asyncio.Queue(maxsize=1)
        self._task: asyncio.Task[None] | None = None
        self._done = False

    def __aiter__(self) -> RelayedStream[EventT]:
        return self

    async def _run(self) -> None:
        try:
            await self._produce(self._queue.put)
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            await self._queue.put(_Failed(error))
        else:
            await self._queue.put(_Finished())

    async def __anext__(self) -> EventT:
        if self._done:
            raise StopAsyncIteration
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())
        producer = self._task
        getter = asyncio.ensure_future(self._queue.get())
        try:
            # Waiting on the producer too means any way it ends reaches the reader.
            await asyncio.wait({getter, producer}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            getter.cancel()
            await self.aclose()
            raise
        if getter.done():
            item = getter.result()
        else:
            getter.cancel()
            if self._queue.empty():
                self._done = True
                self._task = None
                if producer.cancelled():
                    raise asyncio.CancelledError
                failure = producer.exception()
                if failure is not None:
                    raise failure
                raise StopAsyncIteration
            item = self._queue.get_nowait()
        if isinstance(item, _Finished):
            await self.aclose()
            raise StopAsyncIteration
        if isinstance(item, _Failed):
            await self.aclose()
            raise item.error
        return item

    async def aclose(self) -> None:
        """Stop the producer; its provider stream and limiter slot are released."""
        self._done = True
        task, self._task = self._task, None
        if task is None or task.done():
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def relay(
    produce: Callable[[Callable[[EventT], Awaitable[None]]], Awaitable[None]],
) -> AsyncIterator[EventT]:
    """Events that ``produce`` emits through its callback, read in the caller's task."""
    return RelayedStream(produce)
