"""ASGI lifetime observation and independently authenticated operator scraping."""

from contextvars import ContextVar
from dataclasses import dataclass
from hmac import compare_digest
from time import perf_counter

from opentelemetry.trace import Span, SpanKind
from prometheus_client import CONTENT_TYPE_LATEST
from starlette.datastructures import Headers
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .metrics import HTTP_STATUS, METHODS, bounded
from .telemetry import Telemetry, _write, binding, outcome, tag, terminal

_FIXED = {
    "/v1/completions": "completion", "/v1/models": "models", "/v1/session": "session",
    "/v1/projects": "projects", "/v1/usage": "usage", "/v1/stats": "stats",
    "/v1/routing-config": "configuration", "/openapi.json": "schema",
}
_ANALYTICS = frozenset(("cost", "requests", "request", "routing", "diagnostics", "quality", "budgets",
                        "providers", "policies", "experiment", "audit"))


def route_class(path: str) -> str:
    if path in _FIXED:
        return _FIXED[path]
    if path.startswith("/v1/console/") and path[12:] in _ANALYTICS:
        return "analytics"
    if path.startswith("/v1/requests/"):
        tail = path[13:]
        if len(tail) == 36:
            return "request"
        if len(tail) == 45 and tail.endswith("/feedback"):
            return "feedback"
    return "unknown"


def authorized(runtime: Telemetry, values: list[str]) -> bool:
    token = runtime.config.metrics_token
    if token is None or len(values) != 1 or len(values[0]) > 263:
        return False
    value = values[0].encode("utf-8")
    return compare_digest(value, ("Bearer " + token.get_secret_value()).encode("ascii"))


@dataclass
class StreamTiming:
    runtime: Telemetry
    span: Span | None
    started: float
    stream: bool = False
    upstream: bool = False
    emitted: bool = False
    final: bool = False
    failed: bool = False
    disconnect: bool = False
    terminal_outcome: str = "incomplete"

    def first(self, boundary: str) -> None:
        elapsed = perf_counter() - self.started
        tag(self.span, "autopilot.sse." + boundary + "_us", int(elapsed * 1_000_000))
        if (metrics := self.runtime.metrics) is not None:
            _write(lambda: metrics.stream_first.labels(boundary).observe(elapsed))


_stream_timing: ContextVar[StreamTiming | None] = ContextVar("autopilot_stream_timing", default=None)


def upstream_content() -> None:
    timing = _stream_timing.get()
    if timing is not None and timing.stream and not timing.upstream:
        timing.upstream = True
        timing.first("upstream")


def stream_outcome(value: str | None) -> None:
    timing = _stream_timing.get()
    if timing is not None:
        timing.terminal_outcome = "completed" if value == "completed" else "partial" if value == "truncated" else "incomplete"


class TelemetryMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        runtime: Telemetry | None = getattr(scope["app"].state, "telemetry", None) if scope["type"] == "http" else None
        if runtime is None:
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        headers = Headers(scope=scope)
        if path == "/metrics" and runtime.metrics is not None:
            allowed = (scope["method"] == "GET" and not scope["query_string"] and
                       authorized(runtime, headers.getlist("authorization")))
            if allowed:
                from starlette.concurrency import run_in_threadpool

                body = await run_in_threadpool(runtime.metrics.render)
                response = Response(body, headers={"Content-Type": CONTENT_TYPE_LATEST, "Cache-Control": "no-store"})
            else:
                response = Response(status_code=404, headers={"Cache-Control": "no-store"})
            await response(scope, receive, send)
            return
        parents = headers.getlist("traceparent")
        route = route_class(path)
        method = bounded(scope["method"].upper(), METHODS).upper()
        span = runtime.start("http." + route, root=True, parent=parents[0] if len(parents) == 1 else None,
                             kind=SpanKind.SERVER)
        tag(span, "http.request.method", method)
        tag(span, "autopilot.route", route)
        started = perf_counter()
        metrics = runtime.metrics
        timing = StreamTiming(runtime, span, started)
        stream_token = _stream_timing.set(timing)
        status = None
        result = "ok"
        if metrics is not None:
            _write(metrics.active.inc)

        async def incoming() -> Message:
            message = await receive()
            if message["type"] == "http.disconnect":
                timing.disconnect = True
            return message

        async def outgoing(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                timing.stream = Headers(scope=message).get("content-type", "").startswith("text/event-stream")
                if timing.stream and metrics is not None:
                    _write(lambda: metrics.stream.labels("started").inc())
                tag(span, "http.response.status_code", status)
            await send(message)
            if timing.stream and message["type"] == "http.response.body":
                prefix = message.get("body", b"")[:12]
                if not timing.emitted and prefix.startswith(b"event: delta"):
                    timing.emitted = True
                    timing.first("downstream")
                elif prefix.startswith(b"event: final"):
                    timing.final = True
                elif prefix.startswith(b"event: error"):
                    timing.failed = True

        try:
            with binding(runtime, span):
                if route in ("analytics", "session", "projects"):
                    from .telemetry import observe

                    with observe("console.read") as lookup:
                        await self.app(scope, incoming, outgoing)
                        lookup.result = "denied" if status in (401, 403, 404) else "error" if status and status >= 500 else "ok"
                else:
                    await self.app(scope, incoming, outgoing)
        except BaseException as exc:
            result = outcome(exc)
            raise
        finally:
            _stream_timing.reset(stream_token)
            elapsed = perf_counter() - started
            if result == "ok" and status is not None and status >= 400:
                result = "error" if status >= 500 else "rejected"
            if timing.stream:
                result = (timing.terminal_outcome if timing.final else "disconnect" if timing.disconnect else
                          "cancelled" if result == "cancelled" else "partial" if timing.emitted else "incomplete")
                if metrics is not None:
                    _write(lambda: metrics.stream.labels(result).inc())
                    _write(lambda: metrics.stream_time.observe(elapsed))
            tag(span, "autopilot.mode", "stream" if timing.stream else "unary")
            if metrics is not None:
                status_class = bounded(f"{status // 100}xx", HTTP_STATUS) if status else "none"
                _write(lambda: metrics.http.labels(route, method, status_class).inc())
                _write(lambda: metrics.http_time.labels(route).observe(elapsed))
                _write(metrics.active.dec)
            terminal(span, result, elapsed)
