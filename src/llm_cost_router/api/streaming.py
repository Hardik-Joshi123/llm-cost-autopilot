"""SSE projection and deterministic cleanup for completion streams."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
import json

from anyio import CancelScope, create_task_group
from starlette.requests import ClientDisconnect
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from llm_cost_router.api.schemas import CompletionFinancials, CompletionUsage
from llm_cost_router.core.exceptions import ApplicationError, IncompleteProviderStreamError, ProviderExecutionError
from llm_cost_router.observability import get_logger
from llm_cost_router.observability.http import stream_outcome, upstream_content
from llm_cost_router.observability.telemetry import invocation, outcome as observed_outcome
from llm_cost_router.providers.interface import ProviderRequest, ProviderResponseChunk, TokenUsage
from llm_cost_router.providers.streaming import close_on_exit
from llm_cost_router.reliability.deadline import Deadline
from llm_cost_router.reliability.runtime import Execution


logger = get_logger("api.streaming")


def public_usage(usage: TokenUsage | None) -> CompletionUsage | None:
    if usage is None:
        return None
    return CompletionUsage(
        input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
        input_tokens_total=usage.input_tokens_total, total_tokens=usage.total_tokens, total_source=usage.total_source,
    )


def _sse(event: str, payload: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")


async def timed_chunks(
    upstream: AsyncGenerator[ProviderResponseChunk, None], execution: Execution, total: Deadline,
    on_first_pull: Callable[[], None] | None,
) -> AsyncGenerator[ProviderResponseChunk, None]:
    policy = execution.runtime.policy
    wait = total.child(policy.first_content_seconds, "stream_first")
    first = on_first_pull

    async def pull() -> ProviderResponseChunk:
        nonlocal first
        if first is not None:
            first()
            first = None
        return await anext(upstream)

    while True:
        try:
            chunk = await wait.run(pull)
        except StopAsyncIteration:
            return
        if chunk.delta:
            wait = total.child(policy.stream_idle_seconds, "stream_idle")
        yield chunk


async def completion_events(
    upstream: AsyncGenerator[ProviderResponseChunk, None],
    request: ProviderRequest,
    provider: str,
    finalize: Callable[[ProviderResponseChunk | None, BaseException | None, str | None], Awaitable[CompletionFinancials]],
    *,
    capture_for_verifier: bool,
    before_dispatch: Callable[[], Awaitable[None]] | None = None,
    execution: Execution | None = None,
    total: Deadline | None = None,
    on_first_pull: Callable[[], None] | None = None,
) -> AsyncGenerator[bytes, None]:
    recorded = False
    terminal = None
    last = None
    text: list[str] = []
    size = 0
    identity = {"provider": provider, "request_id": request.request_id, "trace_id": request.trace_id}
    legacy = None

    def first_pull() -> None:
        nonlocal legacy
        if on_first_pull is not None:
            on_first_pull()
        else:
            legacy = invocation(provider, "original", "stream")

    async def record(
        chunk: ProviderResponseChunk | None, error: BaseException | None, answer: str | None = None,
    ) -> CompletionFinancials | None:
        nonlocal recorded
        recorded = True
        if legacy is not None:
            result = observed_outcome(error) if error is not None else "completed" if chunk and chunk.terminal else "incomplete"
            legacy.finish(result, usage=bool(chunk and chunk.terminal and chunk.usage is not None))
        with CancelScope(shield=True):
            try:
                return await finalize(chunk, error, answer)
            except Exception as exc:
                logger.error("Stream finalization failed", extra={"exception_type": type(exc).__name__})
                return None

    try:
        try:
            async with close_on_exit(upstream.aclose):
                if before_dispatch is not None:
                    await before_dispatch()
                if execution is not None and total is not None:
                    chunks = timed_chunks(upstream, execution, total, first_pull)
                else:
                    first_pull()
                    chunks = upstream
                async for chunk in chunks:
                    last = chunk
                    if chunk.terminal:
                        terminal = chunk
                        break
                    if not chunk.delta:
                        continue
                    upstream_content()
                    if capture_for_verifier:
                        size += len(chunk.delta)
                        if size <= 100_000:
                            text.append(chunk.delta)
                        else:
                            text.clear()
                            capture_for_verifier = False
                    yield _sse("delta", dict(identity, model=chunk.model or request.model, index=chunk.index, delta=chunk.delta))
                if terminal is None or terminal.outcome is None:
                    raise IncompleteProviderStreamError("Provider did not supply a terminal stream state.")
            answer = "".join(text) if capture_for_verifier else None
            financial = await record(terminal, None, answer)
            if financial is None:
                raise ProviderExecutionError("Stream finalization failed.")
        except Exception as exc:
            if not isinstance(exc, ApplicationError):
                logger.error("Unexpected stream failure", extra={"exception_type": type(exc).__name__})
            error = exc if isinstance(exc, ApplicationError) else ProviderExecutionError("Unexpected provider stream failure.")
            error_financial = await record(terminal or last, exc) if not recorded else None
            payload = dict(identity, model=request.model, error_code=error.error_code, detail=error.client_detail)
            if error_financial is not None:
                payload["financial"] = error_financial.model_dump(mode="json")
            yield _sse("error", payload)
        else:
            usage = public_usage(terminal.usage)
            stream_outcome(terminal.outcome)
            yield _sse("final", dict(
                identity, model=terminal.model or request.model, index=terminal.index, finish_reason=terminal.finish_reason,
                outcome=terminal.outcome, latency_ms=terminal.latency_ms, usage=usage.model_dump() if usage else None,
                financial=financial.model_dump(mode="json"),
            ))
    finally:
        if not recorded:
            await record(last, asyncio.CancelledError())


class CompletionStreamResponse(StreamingResponse):
    """Listen for disconnect even if the provider is stalled before the next write."""

    def __init__(self, events: AsyncGenerator[bytes, None]) -> None:
        self.events = events
        super().__init__(events, media_type="text/event-stream", headers={
            "Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no",
        })

    async def stream_response(self, send: Send) -> None:
        async with close_on_exit(self.events.aclose):
            await super().stream_response(send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with create_task_group() as tasks:
            async def write() -> None:
                try:
                    await self.stream_response(send)
                except (OSError, ClientDisconnect):
                    pass
                finally:
                    tasks.cancel_scope.cancel()

            tasks.start_soon(write)
            await self.listen_for_disconnect(receive)
            tasks.cancel_scope.cancel()
        if self.background is not None:
            await self.background()
