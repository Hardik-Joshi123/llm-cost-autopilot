"""Controlled privacy and exporter failure probes without an external collector."""

import asyncio
from io import StringIO
import logging
from pathlib import Path
from threading import Event
from time import perf_counter
from uuid import uuid4

import httpx
import openai
from opentelemetry.sdk.trace.export import SpanExporter

from llm_cost_router.benchmarking.observability import configured, selected
from llm_cost_router.benchmarking.security_hardening import environment
from llm_cost_router.benchmarking.security_isolation import counts, exchange, provision
from llm_cost_router.observability.config import TelemetryConfig
from llm_cost_router.observability.export import OTLPHTTP
from llm_cost_router.observability.telemetry import Telemetry, binding, observe


class BlockedExporter(SpanExporter):
    def __init__(self):
        self.entered = Event()
        self.release = Event()

    def export(self, spans):
        self.entered.set()
        self.release.wait(6)
        raise RuntimeError("controlled exporter failure")

    def shutdown(self):
        pass


async def exporter_failure(root: Path) -> dict:
    count = 0
    expected_endpoint = "http://127.0.0.1:4318/v1/traces"
    wire = OTLPHTTP(TelemetryConfig(tracing="otlp", endpoint=expected_endpoint, allow_local_http=True,
                                    environment="test", export_timeout=.2))

    def unavailable(request: httpx.Request) -> httpx.Response:
        nonlocal count
        count += 1
        assert request.url == expected_endpoint and request.headers["content-type"] == "application/x-protobuf"
        assert request.content
        return httpx.Response(503)

    wire.client.close()
    wire.client = httpx.Client(transport=httpx.MockTransport(unavailable), trust_env=False, follow_redirects=False)
    blocked = BlockedExporter()
    key = uuid4().hex + uuid4().hex
    config = TelemetryConfig(tracing="local", metrics=True, metrics_token=key, sample_ratio=1,
                             environment="test", queue_size=32, shutdown_timeout=.05)
    fast = Telemetry(config, exporter=wire, background=True)
    slow = Telemetry(config, exporter=blocked, background=True)
    fast_metrics, slow_metrics = fast.metrics, slow.metrics
    assert fast_metrics is not None and slow_metrics is not None
    try:
        with binding(fast):
            with observe("routing.policy"):
                pass
        fast.close()
        assert count == 1
        data = fast_metrics.render().decode()
        assert any(row.labels["result"] == "failed" and row.value == 1
                   for row in selected(data, "telemetry_export_spans_total"))
        async with environment(root) as (app, _, tenant):
            app.state.telemetry = slow
            project = provision(tenant, "Slow exporter")
            start = perf_counter()
            result, _ = await exchange(app, project.key, tag="telemetry-failure")
            elapsed = (perf_counter() - start) * 1000
            assert result["status"] == 200 and result["calls"] == 1
            denied, _ = await exchange(app, None, tag="telemetry-failure-denied")
            assert denied["status"] == 401 and denied["calls"] == 0
            recorded = counts(tenant)
            assert recorded["attempts"] == recorded["reservations"] == 1
        assert await asyncio.to_thread(blocked.entered.wait, 2)

        with binding(slow):
            for _ in range(80):
                with observe("routing.policy"):
                    pass
        begin = perf_counter()
        slow.close()
        shutdown_ms = (perf_counter() - begin) * 1000
        assert shutdown_ms < 1000
        blocked.release.set()
        # Drain after proving the first bounded shutdown returned.
        for _ in range(30):
            evidence = {row.labels["result"]: row.value for row in selected(
                slow_metrics.render().decode(), "telemetry_export_spans_total",
            )}
            if evidence.get("failed", 0) > 0:
                break
            await asyncio.sleep(.01)
        assert evidence["saturated"] and evidence["timeout"] and evidence["failed"]
        return {"gateway_calls": result["calls"], "gateway_http": result["status"], "denied_calls": denied["calls"],
                "records": recorded, "gateway_elapsed_ms": elapsed, "shutdown_elapsed_ms": shutdown_ms,
                "queue_capacity": config.queue_size, "shutdown_budget_seconds": config.shutdown_timeout,
                "export_metric_observations": evidence, "otlp_mock_transport_attempts_after_503": count}
    finally:
        blocked.release.set()


async def privacy(root: Path) -> dict:
    runtime, exporter, scrape_key = configured()
    content, exception, credential, baggage, answer = (uuid4().hex for _ in range(5))
    captured = StringIO()
    logger = logging.getLogger("llm_cost_router")
    handler = logging.StreamHandler(captured)
    logger.addHandler(handler)
    try:
        async with environment(root) as (app, _, tenant):
            project = provision(tenant, "Privacy")
            app.state.telemetry = runtime
            request_body = {"prompt": content, "max_tokens": 8}
            idempotency_key = uuid4().hex
            adapter = app.state.providers["openai"]
            sdk = adapter._client.chat.completions
            generate = sdk.create

            async def mock_answer(**kwargs):
                response = await generate(**kwargs)
                choice = response.choices[0]
                return response.model_copy(update={"choices": [choice.model_copy(
                    update={"message": choice.message.model_copy(update={"content": answer})},
                )]})

            sdk.create = mock_answer
            ordinary, _ = await exchange(app, project.key, tag="privacy", body=request_body,
                                         headers=[("baggage", f"private={baggage}")], idempotency=idempotency_key)
            assert ordinary["status"] == 200 and ordinary["output"] == answer
            key = project.key.token.get_secret_value()

            async def failed(**kwargs):
                from llm_cost_router.benchmarking.fixtures import invocation

                invocation.get().calls += 1
                request = httpx.Request("POST", "https://offline.invalid", headers={"Authorization": "Bearer " + credential})
                raise openai.APIConnectionError(message=exception, request=request)

            sdk.create = failed
            failure, packet = await exchange(app, project.key, tag="private-failure", body=request_body)
            assert failure["status"] >= 400 and failure["calls"] == 1
            report = [runtime.metrics.render().decode(), captured.getvalue(), str(packet),
                      *(span.to_json() for span in exporter.get_finished_spans())]
            markers = (content, exception, credential, baggage, answer, idempotency_key, key, scrape_key)
            assert not any(marker in artifact for marker in markers for artifact in report)
    finally:
        logger.removeHandler(handler)
        handler.close()
        runtime.close()
    return {"canaries": len(markers), "matches": 0, "ordinary_http": ordinary["status"], "failure_http": failure["status"],
            "scan_surfaces": ["actual spans, attributes, events and resources", "Prometheus registry",
                              "controlled logger records", "public error response"],
            "mock_provider_attempts": ordinary["calls"] + failure["calls"]}
