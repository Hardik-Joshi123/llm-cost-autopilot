"""Focused verification of real telemetry across disposable application boundaries."""

import asyncio
from collections import Counter
from pathlib import Path
from threading import Event
from time import perf_counter
from uuid import uuid4

import httpx
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client.parser import text_string_to_metric_families
from pydantic import ValidationError
import pytest

from llm_cost_router import settings
from llm_cost_router.api.app import create_app
from llm_cost_router.benchmarking.security_hardening import environment, policy, quota_state
from llm_cost_router.benchmarking.security_isolation import counts, disconnected, exchange, provision
from llm_cost_router.observability.config import TelemetryConfig
from llm_cost_router.observability.telemetry import Telemetry, binding, invocation, observe, propagate
from llm_cost_router.workers import celery_app

ROOT = Path(__file__).resolve().parents[1]


def runtime(*, tracing="local", ratio=1.0, metrics=True, **options):
    token = uuid4().hex + uuid4().hex
    exporter = InMemorySpanExporter()
    return Telemetry(TelemetryConfig(
        tracing=tracing, environment="test", sample_ratio=ratio, metrics=metrics, metrics_token=token,
        **{key: value for key, value in options.items() if key in TelemetryConfig.model_fields},
    ), exporter=options.get("exporter", exporter), background=options.get("background", False))


def samples(body: str, name: str) -> list:
    return [sample for family in text_string_to_metric_families(body) for sample in family.samples if sample.name == name]


@pytest.mark.parametrize("values", [
    {"metrics": True}, {"metrics": True, "metrics_token": "too-short"},
    {"tracing": "otlp"}, {"tracing": "otlp", "endpoint": "http://collector.example/v1/traces"},
    {"tracing": "otlp", "endpoint": "https://user:password@collector.example/v1/traces"},
    {"tracing": "otlp", "endpoint": "https://collector.example/v1/traces?key=secret"},
    {"tracing": "otlp", "endpoint": "http://127.0.0.1:4318/v1/traces", "allow_local_http": True, "environment": "production"},
    {"sample_ratio": 1.1}, {"queue_size": 10}, {"worker_metrics_port": 9464},
])
def test_operator_configuration_rejects_unsafe_inputs(values):
    with pytest.raises(ValidationError):
        TelemetryConfig(**values)


def test_telemetry_defaults_and_independent_app_registries():
    quiet = TelemetryConfig()
    assert quiet.tracing == "off" and not quiet.metrics
    first, second = runtime(), runtime()
    a, b = create_app(telemetry=first), create_app(telemetry=second)
    assert a.state.telemetry.metrics.registry is not b.state.telemetry.metrics.registry
    with binding(first):
        with observe("routing.policy"):
            pass
    assert samples(first.metrics.render().decode(), "llm_autopilot_operations_total")
    assert not samples(second.metrics.render().decode(), "llm_autopilot_operations_total")
    span = first.exporter.get_finished_spans()[0]
    assert span.resource.attributes["service.name"] == "llm-cost-autopilot-gateway"
    assert span.resource.attributes["deployment.environment.name"] == "test"
    first.close()
    second.close()


@pytest.mark.asyncio
async def test_authenticated_request_sse_replay_and_scrape_export_real_evidence():
    telemetry = runtime()
    outer_trace, outer_span = uuid4().hex, uuid4().hex[:16]
    private_prompt, baggage, replay_key = uuid4().hex, uuid4().hex, uuid4().hex
    carrier = [("traceparent", f"00-{outer_trace}-{outer_span}-01"), ("tracestate", "custom=private"),
               ("baggage", f"tenant={baggage}"), ("x-request-id", uuid4().hex)]
    async with environment(ROOT) as (app, _, tenant):
        app.state.telemetry = telemetry
        project = provision(tenant, "Observation")
        model = {"prompt": private_prompt, "max_tokens": 12}
        first, _ = await exchange(app, project.key, tag="original", body=model, headers=carrier, idempotency=replay_key)
        replay, _ = await exchange(app, project.key, tag="replay", body=model, idempotency=replay_key)
        denied, _ = await exchange(app, None, tag="denied")
        streamed = await disconnected(app, project)
        assert (first["status"], replay["status"], denied["status"], streamed["status"]) == (200, 200, 401, 200)
        assert (first["calls"], replay["calls"], denied["calls"], streamed["calls"]) == (1, 0, 0, 1)
        assert replay["replay"]
        assert counts(tenant)["attempts"] == 2
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            token = telemetry.config.metrics_token.get_secret_value()
            assert (await client.get("/metrics")).status_code == 404
            assert (await client.get("/metrics", headers={"Authorization": "Bearer " + project.root.token.get_secret_value()})).status_code == 404
            reply = await client.get("/metrics", headers={"Authorization": "Bearer " + token})
            assert reply.status_code == 200 and reply.headers["cache-control"] == "no-store"
    spans = telemetry.exporter.get_finished_spans()
    roots = [span for span in spans if span.name == "http.completion"]
    assert len(roots) == 4
    assert len([span for span in spans if span.name == "provider.attempt"]) == 2
    linked = next(span for span in roots if span.links)
    assert len(linked.links) == 1 and linked.links[0].context.trace_id == int(outer_trace, 16)
    assert linked.parent is None and linked.context.trace_id != int(outer_trace, 16)
    assert linked.attributes["autopilot.correlation.request"] == carrier[-1][1]
    assert linked.attributes["autopilot.correlation.accounting"] == str(first["request"])
    root_ids = {span.context.span_id for span in roots}
    assert all(span.parent.span_id in root_ids and span.attributes["autopilot.correlation.attempt"]
               for span in spans if span.name == "provider.attempt")
    assert {span.attributes["autopilot.result"] for span in spans if span.name == "replay.claim"} == {"new", "replay"}
    assert any(span.name == "auth.verify" and span.attributes["autopilot.result"] == "denied" for span in spans)
    assert any(span.attributes.get("autopilot.sse.downstream_us") is not None for span in roots)
    assert '# TYPE llm_autopilot_http_requests_total counter' in reply.text
    assert sum(row.value for row in samples(reply.text, "llm_autopilot_provider_dispatches_total")) == 2
    assert sum(row.value for row in samples(reply.text, "llm_autopilot_http_requests_total")) == 4
    assert samples(reply.text, "llm_autopilot_http_active_requests")[0].value == 0
    representation = reply.text + "\n".join(span.to_json() for span in spans)
    for value in (private_prompt, baggage, replay_key, token, project.key.token.get_secret_value(),
                  "Mock answer original.", "custom=private"):
        assert value not in representation
    telemetry.close()


@pytest.mark.asyncio
async def test_metrics_continue_without_sampled_spans_and_quota_denial_is_local():
    telemetry = runtime(ratio=0)
    async with environment(ROOT) as (app, _, tenant):
        app.state.telemetry = telemetry
        key = provision(tenant, "Quota")
        quota_state(app, policy(org=1, project=1, credential=1))
        first, _ = await exchange(app, key.key, tag="admitted")
        denied, _ = await exchange(app, key.key, tag="quota-denied")
    assert first["calls"] == 1
    assert denied["status"] == 429 and denied["calls"] == 0
    assert telemetry.exporter.get_finished_spans() == ()
    body = telemetry.metrics.render().decode()
    assert sum(item.value for item in samples(body, "llm_autopilot_provider_dispatches_total")) == 1
    assert any(row.labels == {"operation": "quota.project", "result": "denied"}
               for row in samples(body, "llm_autopilot_operations_total"))
    assert not any(row.labels["result"] == "throttled" for row in samples(body, "llm_autopilot_provider_outcomes_total"))
    telemetry.close()


@pytest.mark.asyncio
async def test_precisely_bounded_routes_and_malformed_trace_context():
    telemetry = runtime()
    app = create_app(telemetry=telemetry)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
        for _ in range(30):
            secret = uuid4().hex
            reply = await client.get(f"/unknown/{secret}?key={secret}",
                                     headers={"traceparent": secret, "baggage": f"unsafe={secret}"})
            assert reply.status_code == 404
    rows = samples(telemetry.metrics.render().decode(), "llm_autopilot_http_requests_total")
    assert [(row.labels, row.value) for row in rows] == [({"method": "GET", "route": "unknown", "status": "4xx"}, 30)]
    assert all(not span.links for span in telemetry.exporter.get_finished_spans())
    telemetry.close()


def test_duration_units_and_invocation_deduplication():
    telemetry = runtime()
    observations = (.010, .020, .030, .050, .100)
    for value in observations:
        telemetry.metrics.operation_time.labels("history.query").observe(value)
    with binding(telemetry):
        call = invocation("unsupported-custom-provider", "unsafe-purpose", "unary")
        call.finish("completed", usage=True)
        call.finish("completed", usage=True)
    scrape = telemetry.metrics.render().decode()
    assert samples(scrape, "llm_autopilot_operation_duration_seconds_count")[0].value == 5
    assert samples(scrape, "llm_autopilot_operation_duration_seconds_sum")[0].value == pytest.approx(.210)
    cumulative = {row.labels["le"]: row.value for row in samples(scrape, "llm_autopilot_operation_duration_seconds_bucket")}
    assert [cumulative[label] for label in ("0.01", "0.025", "0.05", "0.1", "+Inf")] == [1, 2, 4, 5, 5]
    assert [(row.labels, row.value) for row in samples(scrape, "llm_autopilot_provider_dispatches_total")] == [
        ({"mode": "unary", "provider": "other", "purpose": "other"}, 1),
    ]
    telemetry.close()


class SlowFailure(SpanExporter):
    def __init__(self):
        self.entered = Event()
        self.finish = Event()

    def export(self, spans):
        self.entered.set()
        self.finish.wait(5)
        raise RuntimeError("synthetic exporter failure with private diagnostic")

    def shutdown(self):
        pass


@pytest.mark.asyncio
async def test_export_failure_and_saturation_cannot_cancel_or_duplicate_accounting():
    exporter = SlowFailure()
    telemetry = runtime(exporter=exporter, background=True, queue_size=32, shutdown_timeout=.05)
    try:
        async with environment(ROOT) as (app, _, tenant):
            app.state.telemetry = telemetry
            project = provision(tenant, "Exporter")
            report, _ = await exchange(app, project.key, tag="export-offline")
            assert report["status"] == 200 and report["calls"] == 1
            assert counts(tenant)["attempts"] == counts(tenant)["reservations"] == 1
            assert await asyncio.to_thread(exporter.entered.wait, 2)
        with binding(telemetry):
            for _ in range(64):
                with observe("routing.policy"):
                    pass
        started = perf_counter()
        telemetry.close()
        assert perf_counter() - started < 1
        values = {row.labels["result"]: row.value for row in samples(
            telemetry.metrics.render().decode(), "llm_autopilot_telemetry_export_spans_total",
        )}
        assert values["saturated"] > 0 and values["timeout"] == 1
    finally:
        exporter.finish.set()


def test_celery_transport_carries_only_a_trace_link(monkeypatch):
    gateway, worker = runtime(), runtime()
    app = celery_app.make_app(settings.get_settings(), broker="memory://")
    monkeypatch.setattr(celery_app, "process_telemetry", lambda: worker)
    identity = uuid4()
    handled = []

    def run_job(value, _):
        handled.append(value)
        with observe("worker.claim") as claim:
            claim.result = "suppressed"
        return "not_claimed"

    monkeypatch.setattr(celery_app, "run_job", run_job)
    task = app.tasks[celery_app.TASK]
    monkeypatch.setattr(task, "apply_async", lambda *, args, headers, **_: task.apply(args=args, headers=headers))
    with binding(gateway):
        with observe("worker.publish") as publication:
            assert set(propagate()) == {"traceparent"}
            celery_app.sender(app)(str(identity))
    delivery = next(span for span in worker.exporter.get_finished_spans() if span.name == "worker.delivery")
    assert delivery.parent is None and len(delivery.links) == 1
    assert delivery.links[0].context.span_id == publication.span.get_span_context().span_id
    assert delivery.attributes["autopilot.result"] == "suppressed"
    assert handled == [identity]
    assert Counter(span.name for span in worker.exporter.get_finished_spans()) == {"worker.claim": 1, "worker.delivery": 1}
    gateway.close()
    worker.close()
