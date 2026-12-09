"""Manual, allowlisted tracing and metric recording without process-global SDK registration."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from inspect import iscoroutinefunction
import re
from threading import Lock
from time import perf_counter
from typing import Literal, TypeGuard
from uuid import UUID

from opentelemetry import context, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.sampling import TraceIdRatioBased
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from .config import TelemetryConfig
from .metrics import MODES, OPERATIONS, PROVIDERS, PURPOSES, RESULTS, Metrics, bounded

RuntimeRole = Literal["gateway", "worker"]
active_telemetry: ContextVar[Telemetry | None] = ContextVar("autopilot_telemetry", default=None)
_PROPAGATOR = TraceContextTextMapPropagator()
_PARENT = re.compile(r"00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}")
_ID = re.compile(r"[0-9a-f]{32}")
_RESULT_STATUS = frozenset(("error", "failure", "failed", "unavailable", "timeout"))
_SIZE_KINDS = frozenset(("rows", "queries", "candidates", "eligible", "compatible", "stale"))


def propagate() -> dict[str, str]:
    if active_telemetry.get() is None:
        return {}
    carrier: dict[str, str] = {}
    _PROPAGATOR.inject(carrier)
    value = carrier.get("traceparent")
    return {"traceparent": value} if valid_parent(value) else {}


def valid_parent(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and len(value) == 55 and _PARENT.fullmatch(value) is not None


def linked_parent(value: object) -> list[trace.Link]:
    if not valid_parent(value):
        return []
    incoming = _PROPAGATOR.extract({"traceparent": value}, context=context.Context())
    parent = trace.get_current_span(incoming).get_span_context()
    return [trace.Link(parent)] if parent.is_valid else []


def outcome(exc: BaseException) -> str:
    from llm_cost_router.core.exceptions import CircuitOpenError, ProviderRateLimitError, ProviderTimeoutError
    from llm_cost_router.auth.permissions import AccessDenied, AuthenticationRequired, OwnedResourceUnavailable
    from llm_cost_router.auth.rate_limit import TooManyRequests
    from llm_cost_router.cost.budget_proposal import BudgetAdmissionError

    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    if isinstance(exc, (ProviderTimeoutError, TimeoutError)):
        return "timeout"
    if isinstance(exc, ProviderRateLimitError):
        return "throttled"
    if isinstance(exc, CircuitOpenError):
        return "circuit_open"
    if isinstance(exc, OwnedResourceUnavailable):
        return "scope_denied"
    if isinstance(exc, (AccessDenied, AuthenticationRequired, TooManyRequests)):
        return "denied"
    if isinstance(exc, BudgetAdmissionError):
        return "denied" if exc.http_status == 409 else "unavailable"
    if getattr(exc, "http_status", None) == 503:
        return "unavailable"
    if type(exc).__module__.startswith("sqlalchemy."):
        return "unavailable"
    return "error"


class Telemetry:
    def __init__(self, config: TelemetryConfig, *, role: RuntimeRole = "gateway",
                 exporter: SpanExporter | None = None, background: bool = False) -> None:
        self.config = config
        self.metrics = Metrics() if config.metrics else None
        self.provider: TracerProvider | None = None
        self.tracer: trace.Tracer | None = None
        self.exporter = exporter
        if config.tracing == "off":
            return
        self.provider = TracerProvider(
            resource=Resource(attributes={"service.name": "llm-cost-autopilot-" + role,
                                          "service.version": "0.1.0",
                                          "deployment.environment.name": config.environment}),
            sampler=TraceIdRatioBased(config.sample_ratio), shutdown_on_exit=False,
            span_limits=SpanLimits(max_attributes=16, max_events=0, max_links=1, max_attribute_length=80),
        )
        if config.tracing == "otlp" or background:
            from .export import OTLPHTTP, QueuedSpans

            self.exporter = exporter or OTLPHTTP(config)
            self.provider.add_span_processor(QueuedSpans(
                self.exporter, config.queue_size, config.shutdown_timeout, self.export_count,
            ))
        else:
            self.exporter = exporter or LocalSpans(config.queue_size)
            self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.tracer = self.provider.get_tracer("llm_cost_router.observability")

    def export_count(self, result: str, count: int) -> None:
        if self.metrics is not None:
            try:
                self.metrics.export.labels(bounded(result, RESULTS)).inc(count)
            except Exception:
                pass

    def close(self) -> None:
        if self.provider is not None:
            try:
                self.provider.shutdown()
            except Exception:
                self.export_count("failed", 1)

    def start(self, name: str, *, root: bool = False, parent: object = None,
              kind: trace.SpanKind = trace.SpanKind.INTERNAL) -> trace.Span | None:
        try:
            return self.tracer.start_span(name, context=context.Context() if root else None, kind=kind,
                                          links=linked_parent(parent) if root else None) if self.tracer else None
        except Exception:
            return None


def _write(callback: Callable[[], object]) -> None:
    try:
        callback()
    except Exception:
        # A metric collector or exporter is never application authority.
        pass


def tag(span: trace.Span | None, name: str, value: str | int | bool) -> None:
    if span is not None:
        _write(lambda: span.set_attribute(name, value))


def correlate(*, request: str | None = None, trace_id: str | None = None,
              accounting: UUID | None = None, attempt: UUID | None = None, job: UUID | None = None) -> None:
    runtime = active_telemetry.get()
    if runtime is None or runtime.tracer is None:
        return
    span = trace.get_current_span()
    for name, value in (("request", request), ("trace", trace_id), ("accounting", accounting), ("attempt", attempt), ("job", job)):
        if isinstance(value, UUID) or isinstance(value, str) and _ID.fullmatch(value):
            tag(span, "autopilot.correlation." + name, str(value))


def terminal(span: trace.Span | None, result: str, elapsed: float) -> None:
    tag(span, "autopilot.result", bounded(result, RESULTS))
    tag(span, "autopilot.duration_us", int(elapsed * 1_000_000))
    if span is not None:
        if result in _RESULT_STATUS:
            _write(lambda: span.set_status(trace.StatusCode.ERROR))
        _write(span.end)


@contextmanager
def binding(runtime: Telemetry | None, span: trace.Span | None = None) -> Iterator[None]:
    token = active_telemetry.set(runtime)
    span_token = context.attach(trace.set_span_in_context(span)) if span is not None else None
    try:
        yield
    finally:
        if span_token is not None:
            context.detach(span_token)
        active_telemetry.reset(token)


class Observation:
    def __init__(self, operation: str, runtime: Telemetry | None) -> None:
        self.operation = bounded(operation, OPERATIONS)
        self.runtime = runtime
        self.span = runtime.start(self.operation) if runtime else None
        self.started = perf_counter() if runtime else 0
        self.result = "ok"

    def finish(self) -> None:
        if self.runtime is None:
            return
        elapsed = perf_counter() - self.started
        record(self.operation, self.result, elapsed)
        terminal(self.span, self.result, elapsed)


def record(operation: str, result: str, elapsed: float | None = None) -> None:
    runtime = active_telemetry.get()
    if runtime is not None and (metrics := runtime.metrics) is not None:
        name, status = bounded(operation, OPERATIONS), bounded(result, RESULTS)
        _write(lambda: metrics.operations.labels(name, status).inc())
        if elapsed is not None:
            _write(lambda: metrics.operation_time.labels(name).observe(max(0, elapsed)))


def measure(operation: str, kind: str, value: int) -> None:
    runtime = active_telemetry.get()
    if runtime is not None and (metrics := runtime.metrics) is not None and kind in _SIZE_KINDS:
        _write(lambda: metrics.observations.labels(bounded(operation, OPERATIONS), kind).observe(max(0, value)))
    if runtime is not None and runtime.tracer and kind in _SIZE_KINDS:
        tag(trace.get_current_span(), "autopilot.count." + kind, max(0, value))


@contextmanager
def observe(operation: str) -> Iterator[Observation]:
    runtime = active_telemetry.get()
    state = Observation(operation, runtime)
    try:
        if state.span is None:
            yield state
        else:
            with binding(runtime, state.span):
                yield state
    except BaseException as exc:
        if runtime is not None and state.result == "ok":
            state.result = outcome(exc)
        raise
    finally:
        state.finish()


def observed(operation: str, classify: Callable[[object], str] | None = None):
    """Instrument explicit boundaries without capturing arguments or returned objects."""
    def decorate(function):
        if iscoroutinefunction(function):
            @wraps(function)
            async def async_call(*args, **kwargs):
                if active_telemetry.get() is None:
                    return await function(*args, **kwargs)
                with observe(operation) as span:
                    result = await function(*args, **kwargs)
                    if classify:
                        _classify(span, classify, result)
                    return result
            return async_call

        @wraps(function)
        def call(*args, **kwargs):
            if active_telemetry.get() is None:
                return function(*args, **kwargs)
            with observe(operation) as span:
                result = function(*args, **kwargs)
                if classify:
                    _classify(span, classify, result)
                return result
        return call
    return decorate


def _classify(span: Observation, classifier: Callable[[object], str], value: object) -> None:
    try:
        span.result = bounded(classifier(value), RESULTS)
    except Exception:
        span.result = "other"


def dispatch_marker(provider: str, purpose: str) -> None:
    runtime = active_telemetry.get()
    if runtime is not None and (metrics := runtime.metrics) is not None:
        _write(lambda: metrics.possible.labels(bounded(provider, PROVIDERS), bounded(purpose, PURPOSES)).inc())


class LocalSpans(SpanExporter):
    """In-process development buffer with a fixed maximum number of finished spans."""

    def __init__(self, size: int) -> None:
        self.spans: deque[ReadableSpan] = deque(maxlen=size)
        self.lock = Lock()

    def export(self, spans) -> SpanExportResult:
        with self.lock:
            self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def get_finished_spans(self) -> tuple[ReadableSpan, ...]:
        with self.lock:
            return tuple(self.spans)

    def shutdown(self) -> None:
        pass


class Invocation:
    """One started adapter invocation, with one terminal observation."""

    def __init__(self, runtime: Telemetry, provider: str, purpose: str, mode: str,
                 *, attempt: UUID | None = None, accounting: UUID | None = None):
        self.runtime = runtime
        self.provider = bounded(provider, PROVIDERS)
        self.purpose = bounded(purpose, PURPOSES)
        self.mode = bounded(mode, MODES)
        self.started = perf_counter()
        self.stopped: float | None = None
        self.span = runtime.start("provider.attempt", kind=trace.SpanKind.CLIENT)
        self.finished = False
        for key, value in (("provider", self.provider), ("purpose", self.purpose), ("mode", self.mode)):
            tag(self.span, "autopilot." + key, value)
        if attempt is not None:
            tag(self.span, "autopilot.correlation.attempt", str(attempt))
        if accounting is not None:
            tag(self.span, "autopilot.correlation.accounting", str(accounting))

    def stop_clock(self) -> None:
        if self.stopped is None:
            self.stopped = perf_counter()

    def finish(self, result: str, *, usage: bool = False, cost_complete: bool = False,
               persisted: bool | None = None) -> None:
        if self.finished:
            return
        self.finished = True
        self.stop_clock()
        elapsed = (self.stopped if self.stopped is not None else perf_counter()) - self.started
        state = bounded(result, RESULTS)
        tag(self.span, "autopilot.usage_available", usage)
        tag(self.span, "autopilot.cost_complete", cost_complete)
        if persisted is not None:
            tag(self.span, "autopilot.settlement_persisted", persisted)
        terminal(self.span, state, elapsed)
        if (metrics := self.runtime.metrics) is not None:
            _write(lambda: metrics.provider.labels(self.provider, self.purpose, state).inc())
            if state != "not_dispatched":
                _write(lambda: metrics.dispatches.labels(self.provider, self.purpose, self.mode).inc())
                _write(lambda: metrics.provider_time.labels(self.provider, self.mode).observe(elapsed))
                _write(lambda: metrics.coverage.labels("usage", "known" if usage else "missing").inc())
                _write(lambda: metrics.coverage.labels("cost", "known" if cost_complete else "missing").inc())


def invocation(provider: str, purpose: str, mode: str, **identities: UUID | None) -> Invocation | None:
    runtime = active_telemetry.get()
    return Invocation(runtime, provider, purpose, mode, **identities) if runtime is not None else None
