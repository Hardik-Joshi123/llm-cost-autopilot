"""Per-stream state and deadline shared by the async providers."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from enum import Enum
from typing import TypeVar

from anyio import CancelScope

from llm_cost_router.core.exceptions import ProviderTimeoutError
from llm_cost_router.providers.interface import ProviderRequest, ProviderResponseChunk, TokenUsage
from llm_cost_router.providers.normalization import classify_outcome

T = TypeVar("T")


@asynccontextmanager
async def close_on_exit(close: Callable[[], Awaitable[None]]) -> AsyncIterator[None]:
    """Close a resource even when an ASGI cancellation scope was cancelled."""
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        try:
            with CancelScope(shield=True):
                async with asyncio.timeout(5):
                    await close()
        except Exception:
            # Preserve the original error or cancellation during teardown.
            if not failed:
                raise


class StreamState:
    """Track metadata and whether answer text was seen without storing it."""

    def __init__(self, provider: str, request: ProviderRequest, timeout: float) -> None:
        self.provider = provider
        self.request = request
        self.loop = asyncio.get_running_loop()
        self.started = self.loop.time()
        self.deadline = self.started + timeout
        self._model: str | None = None
        self._model_conflict = False
        self.response_id: str | None = None
        self.finish_reason: str | Enum | None = None
        self.block_reason: str | Enum | None = None
        self.blocked = False
        self.non_text = False
        self.has_text = False
        self.index = 0

    @property
    def model(self) -> str | None:
        return self._model

    @model.setter
    def model(self, value: str | None) -> None:
        if value and value.strip():
            self._model_conflict |= self._model is not None and self._model != value
            self._model = value

    async def wait(self, operation: Callable[[], Awaitable[T]]) -> T:
        # Each await shares one absolute deadline. No cancellation scope spans yield.
        try:
            if self.loop.time() >= self.deadline:
                raise TimeoutError
            async with asyncio.timeout_at(self.deadline):
                value = await operation()
        except TimeoutError:
            raise ProviderTimeoutError("Provider stream timed out.") from None
        return value

    async def read(self, stream: AsyncIterator[T]) -> AsyncIterator[T]:
        while True:
            try:
                event = await self.wait(lambda: anext(stream))
            except StopAsyncIteration:
                return
            yield event

    def delta(self, text: str) -> ProviderResponseChunk:
        self.has_text |= bool(text.strip())
        return self._chunk(delta=text)

    def terminal(self, usage: TokenUsage | None, *, ended: bool, has_candidate: bool = True) -> ProviderResponseChunk:
        outcome, finish, _ = classify_outcome(
            provider=self.provider, has_text=self.has_text, finish_reason=self.finish_reason,
            block_reason=self.block_reason, blocked=self.blocked,
            has_candidate=has_candidate or not ended, unfinished=not ended, non_text=self.non_text,
        )
        return self._chunk(
            terminal=True, finish_reason=finish, outcome=outcome, usage=usage,
            latency_ms=(self.loop.time() - self.started) * 1000,
        )

    def _chunk(self, **fields) -> ProviderResponseChunk:
        chunk = ProviderResponseChunk(
            index=self.index, provider=self.provider,
            model=self.model or self.request.model,
            reported_model=None if self._model_conflict else self.model,
            provider_response_id=self.response_id,
            request_id=self.request.request_id, trace_id=self.request.trace_id, **fields,
        )
        self.index += 1
        return chunk
