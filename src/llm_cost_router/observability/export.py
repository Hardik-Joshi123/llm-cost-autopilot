"""Bounded asynchronous span export with a fixed queue and one network attempt."""

from collections.abc import Callable, Sequence
from queue import Empty, Full, Queue
from ssl import create_default_context
from threading import Event, Thread

import httpx
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from .config import TelemetryConfig


class OTLPHTTP(SpanExporter):
    """Send one OTLP protobuf request. Redirects and ambient proxies are disabled."""

    def __init__(self, config: TelemetryConfig) -> None:
        assert config.endpoint is not None
        self.endpoint = config.endpoint
        headers = {"Content-Type": "application/x-protobuf"}
        if config.exporter_token:
            headers["Authorization"] = "Bearer " + config.exporter_token.get_secret_value()
        verify = create_default_context(cafile=str(config.exporter_ca_file)) if config.exporter_ca_file else True
        self.client = httpx.Client(headers=headers, timeout=config.export_timeout, trust_env=False, follow_redirects=False, verify=verify,
                                   limits=httpx.Limits(max_connections=1, max_keepalive_connections=1))

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        # Stream the reply so a peer cannot make us buffer an unbounded body.
        with self.client.stream("POST", self.endpoint, content=encode_spans(spans).SerializeToString()) as response:
            return SpanExportResult.SUCCESS if 200 <= response.status_code < 300 else SpanExportResult.FAILURE

    def shutdown(self) -> None:
        self.client.close()


class QueuedSpans(SpanProcessor):
    def __init__(self, exporter: SpanExporter, size: int, shutdown_timeout: float, observe: Callable[[str, int], None]) -> None:
        self.exporter = exporter
        self.queue: Queue[ReadableSpan] = Queue(size)
        self.closing = Event()
        self.timeout = shutdown_timeout
        self.observe = observe
        self.worker = Thread(target=self._drain, name="autopilot-otlp", daemon=True)
        self.worker.start()

    def on_end(self, span: ReadableSpan) -> None:
        if self.closing.is_set():
            return
        try:
            self.queue.put_nowait(span)
        except Full:
            self.observe("saturated", 1)

    def on_start(self, span: Span, parent_context=None) -> None:
        pass

    def _drain(self) -> None:
        try:
            while not self.closing.is_set() or not self.queue.empty():
                try:
                    batch = [self.queue.get(timeout=.1)]
                except Empty:
                    continue
                while len(batch) < 64:
                    try:
                        batch.append(self.queue.get_nowait())
                    except Empty:
                        break
                try:
                    result = self.exporter.export(batch)
                    self.observe("exported" if result is SpanExportResult.SUCCESS else "failed", len(batch))
                except Exception:
                    self.observe("failed", len(batch))
                finally:
                    for _ in batch:
                        self.queue.task_done()
        finally:
            try:
                self.exporter.shutdown()
            except Exception:
                self.observe("failed", 1)

    def shutdown(self) -> None:
        self.closing.set()
        self.worker.join(self.timeout)
        if self.worker.is_alive():
            self.observe("timeout", 1)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        # The request path never waits for exporter completion.
        return self.queue.unfinished_tasks == 0
