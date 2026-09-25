"""Deterministic fixture adapter for offline tests and experiments."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from .models import CompletionRequest, CompletionResponse
from .service import Credentials


class MockAdapter:
    def __init__(self, fixtures: Iterable[CompletionResponse | Exception]) -> None:
        self._fixtures = deque(fixtures)
        self.requests: list[CompletionRequest] = []
        self.closed = False

    async def complete(
        self, request: CompletionRequest, credentials: Credentials | None
    ) -> CompletionResponse:
        if self.closed:
            raise RuntimeError("MockAdapter is closed")
        self.requests.append(request)
        if not self._fixtures:
            raise RuntimeError("MockAdapter has no remaining fixture")
        fixture = self._fixtures.popleft()
        if isinstance(fixture, Exception):
            raise fixture
        return fixture

    async def close(self) -> None:
        self.closed = True
