"""Fake provider streams in each SDK's documented event shapes, built from final objects.

Each helper takes the outcomes of consecutive calls: a final response object
(streamed as deltas, then the final event) or an exception raised when the stream
opens. The last outcome repeats for further calls. Streams record ``closed``.
"""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import AsyncMock, MagicMock


class FakeStream:
    """An async iterator of events; an exception item is raised when reached."""

    def __init__(self, events: Iterable[Any], *, request_id: str | None = None) -> None:
        self._events = list(events)
        self.closed = False
        self.response = NS(headers={"x-request-id": request_id} if request_id else {})

    def __aiter__(self) -> FakeStream:
        return self

    async def __anext__(self) -> Any:
        if not self._events:
            raise StopAsyncIteration
        item = self._events.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return await item()
        return item

    async def close(self) -> None:
        self.closed = True

    async def aclose(self) -> None:
        self.closed = True


def _outcomes(outcomes: tuple[Any, ...]):
    pending = list(outcomes)

    def next_outcome() -> Any:
        outcome = pending.pop(0) if len(pending) > 1 else pending[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    return next_outcome


def openai_events(raw: Any) -> list[Any]:
    events: list[Any] = []
    for item in raw.output:
        if item.type == "message":
            events.extend(NS(type="response.output_text.delta", delta=part.text)
                          for part in item.content if part.type == "output_text")
        elif item.type == "function_call":
            events.append(NS(type="response.output_item.done", item=item))
    final = "response.incomplete" if getattr(raw, "status", None) == "incomplete" else "response.completed"
    events.append(NS(type=final, response=raw))
    return events


def openai_create(*outcomes: Any) -> AsyncMock:
    """``responses.create`` returning a Responses event stream per call."""
    next_outcome = _outcomes(outcomes)
    streams: list[FakeStream] = []

    async def create(**params: Any) -> FakeStream:
        assert params.get("stream") is True
        stream = FakeStream(openai_events(next_outcome()))
        streams.append(stream)
        return stream

    mock = AsyncMock(side_effect=create)
    mock.streams = streams
    return mock


class _AnthropicStream(FakeStream):
    def __init__(self, raw: Any) -> None:
        events: list[Any] = []
        for block in raw.content:
            if block.type == "text":
                events.append(NS(type="text", text=block.text))
            elif block.type == "thinking":
                events.append(NS(type="thinking", thinking=block.thinking))
            elif block.type == "tool_use":
                events.append(NS(type="content_block_stop", content_block=block))
        super().__init__(events)
        self._raw = raw

    async def get_final_message(self) -> Any:
        return self._raw


class _AnthropicManager:
    def __init__(self, outcome: Any) -> None:
        self._outcome = outcome
        self.stream: _AnthropicStream | None = None

    async def __aenter__(self) -> _AnthropicStream:
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        self.stream = _AnthropicStream(self._outcome)
        return self.stream

    async def __aexit__(self, *_: object) -> None:
        if self.stream is not None:
            self.stream.closed = True


def anthropic_stream(*outcomes: Any) -> MagicMock:
    """``messages.stream``: a context manager whose stream ends in the final message."""
    pending = list(outcomes)
    managers: list[_AnthropicManager] = []

    def stream(**_params: Any) -> _AnthropicManager:
        manager = _AnthropicManager(pending.pop(0) if len(pending) > 1 else pending[0])
        managers.append(manager)
        return manager

    mock = MagicMock(side_effect=stream)
    mock.managers = managers
    return mock


def gemini_stream(*outcomes: Any) -> AsyncMock:
    """``aio.models.generate_content_stream``: one chunk holding the whole response."""
    next_outcome = _outcomes(outcomes)
    streams: list[FakeStream] = []

    async def generate(**_params: Any) -> FakeStream:
        stream = FakeStream([next_outcome()])
        streams.append(stream)
        return stream

    mock = AsyncMock(side_effect=generate)
    mock.streams = streams
    return mock


def chat_chunks(raw: Any) -> list[Any]:
    choice = raw.choices[0]
    message = choice.message
    calls = [
        NS(index=index, id=call.id, function=NS(name=call.function.name, arguments=call.function.arguments))
        for index, call in enumerate(getattr(message, "tool_calls", None) or ())
    ]
    model = getattr(raw, "model", None)
    return [
        NS(choices=[NS(index=0, delta=NS(content=message.content, tool_calls=calls or None),
                       finish_reason=None)], usage=None, model=model),
        NS(choices=[NS(index=0, delta=NS(content=None, tool_calls=None),
                       finish_reason=choice.finish_reason)], usage=None, model=model),
        NS(choices=[], usage=getattr(raw, "usage", None), model=model),
    ]


def chat_create(*outcomes: Any) -> AsyncMock:
    """``chat.completions.create`` returning a chunk stream per call."""
    next_outcome = _outcomes(outcomes)
    streams: list[FakeStream] = []

    async def create(**params: Any) -> FakeStream:
        assert params.get("stream") is True
        raw = next_outcome()
        stream = FakeStream(chat_chunks(raw), request_id=getattr(raw, "_request_id", None))
        streams.append(stream)
        return stream

    mock = AsyncMock(side_effect=create)
    mock.streams = streams
    return mock
