"""Bounded B25 experiments against mocked SDKs and disposable migrated SQLite."""

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
from typing import Any
from uuid import UUID, uuid4

import httpx
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client.parser import text_string_to_metric_families

from llm_cost_router.benchmarking import adaptive_optimization as b21
from llm_cost_router.benchmarking import recovery, reliability
from llm_cost_router.benchmarking.fixtures import Probe, invocation
from llm_cost_router.benchmarking.runner import _fixtures_for, isolated_gateway
from llm_cost_router.benchmarking.security_hardening import environment, pending_worker
from llm_cost_router.benchmarking.security_isolation import controlled_history, counts, disconnected, exchange, provision
from llm_cost_router.budget.policy import BudgetPolicy, HardPolicy
from llm_cost_router.learning.history import Window, read_history
from llm_cost_router.observability.config import TelemetryConfig
from llm_cost_router.observability.telemetry import Telemetry, binding, correlate, propagate, terminal
from llm_cost_router.reliability.fallback import FallbackPolicy
from llm_cost_router.reliability.policy import ReliabilityPolicy, RetryPolicy
from llm_cost_router.reliability.runtime import Reliability
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.router import Router
from llm_cost_router.verification.policy import VerificationPolicy
from llm_cost_router.verification.recovery_policy import RecoveryPolicy
from llm_cost_router.workers.repository import Jobs
from llm_cost_router.workers.runtime import execute


def configured(*, traces=True, metrics=True):
    key = uuid4().hex + uuid4().hex
    exporter = InMemorySpanExporter()
    runtime = Telemetry(TelemetryConfig(tracing="local" if traces else "off", metrics=metrics,
                                       sample_ratio=1, environment="test", metrics_token=key), exporter=exporter)
    return runtime, exporter, key


def selected(scrape: str, name: str):
    return [row for family in text_string_to_metric_families(scrape) for row in family.samples
            if row.name == "llm_autopilot_" + name]


def observed_sample(rows: Sequence[float]) -> dict[str, float | int | None]:
    ordered = sorted(rows)
    return {"samples": len(rows), "median_ms": median(rows) if rows else None,
            "max_ms": max(rows) if rows else None, "p95_ms": ordered[(95 * len(rows) + 99) // 100 - 1] if len(rows) >= 20 else None}


def serialize_spans(spans) -> list[dict]:
    """Export actual SDK identifiers, timings and privacy-reviewed attributes."""
    return [{
        "name": span.name, "trace": f"{span.context.trace_id:032x}", "span": f"{span.context.span_id:016x}",
        "parent": f"{span.parent.span_id:016x}" if span.parent else None,
        "links": [{"trace": f"{link.context.trace_id:032x}", "span": f"{link.context.span_id:016x}"} for link in span.links],
        "duration_ms": (span.end_time - span.start_time) / 1e6, "status": span.status.status_code.name,
        "attributes": dict(span.attributes), "events": len(span.events),
    } for span in spans]


def observed_case(result: dict, label: str, spans) -> dict:
    return {"case": label, "status": result["status"], "calls": result["calls"], "replayed": result.get("replay", False),
            "roots": [span.name for span in spans if span.parent is None],
            "span_count": len(spans), "spans": serialize_spans(spans)}


async def retries_and_fallback(root: Path, runtime, exporter):
    rows = []
    alternative = "claude-sonnet-5"
    async with isolated_gateway(_fixtures_for({reliability.MODEL, alternative}), .45, root) as (app, ledger):
        app.state.telemetry = runtime
        app.state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), reliability.MODEL)))
        app.state.offline_openai_client = app.state.providers["openai"]._client
        app.state.candidate_credentials = {"openai": True, "anthropic": True}
        limits = ReliabilityPolicy(
            id="b25-offline-retry",
            retry=RetryPolicy(max_attempts=2, allowed=("unavailable",), base_seconds=.003,
                              jitter="none", allow_ambiguous_dispatch=True),
        )
        for label, action in (("retry", "success"), ("fallback", "server")):
            start = len(exporter.get_finished_spans())
            fault = reliability.Fault(label, ("server", action), False)
            reliability._provider(app, fault)
            app.state.reliability = Reliability(limits, origin="synthetic_fixture")
            app.state.fallback_policy = FallbackPolicy(
                id="b25-offline-fallback", candidates=(alternative,), transitions=(("openai", "anthropic"),),
                allowed=("unavailable",), allow_ambiguous_dispatch=True, allow_unknown_context=True,
            ) if label == "fallback" else None
            result = await reliability._invoke(app, ledger, reliability._case(fault))
            assert result["http"] == 200 and result["provider_invocations"] == (3 if label == "fallback" else 2)
            rows.append(observed_case({"status": result["http"], "calls": result["provider_invocations"]}, label,
                                      exporter.get_finished_spans()[start:]))
    return rows


async def escalation(root: Path, runtime, exporter):
    fixture = next(row for row in recovery._cases(root) if row.expected_original is False and row.expected_alternative is True)
    pricing = _fixtures_for({recovery.ORIGINAL, recovery.ALTERNATIVE})
    async with isolated_gateway(pricing, 5, root) as (app, ledger):
        app.state.telemetry = runtime
        app.state.candidate_credentials = dict.fromkeys(app.state.providers, True)
        app.state.verification_mode = "selective"
        app.state.verification_policy = VerificationPolicy(
            id="b25-local-check", population="controlled-observability", default_scope="required",
            max_operations=0, local_cases=(recovery._binding(fixture),),
        )
        app.state.verification_origin = "synthetic_fixture"
        app.state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), recovery.ORIGINAL)))
        app.state.recovery_policy = RecoveryPolicy(id="b25-replacement", candidates=(recovery.ALTERNATIVE,), allow_indeterminate=True)
        app.state.providers["openai"]._client.chat.completions.create = recovery._sdk((fixture,))
        start = len(exporter.get_finished_spans())
        result = await recovery._invoke(app, ledger, fixture)
        spans = exporter.get_finished_spans()[start:]
        assert any(span.attributes.get("autopilot.purpose") == "escalation" for span in spans)
        return observed_case({"status": result["status"], "calls": result["calls"]}, "quality-escalation", spans)


async def traced_worker(app, ledger, tenant, key, runtime, exporter, label):
    start = len(exporter.get_finished_spans())
    async with pending_worker(app, ledger, tenant, label) as (body, wire, published, offline):
        publisher = app.state.durable_verification.publisher
        carrier = {}

        def send(identity: str) -> None:
            carrier.update(propagate())
            published.append(identity)

        publisher.send = send
        first, _ = await exchange(app, key, tag=label, body=body.model_dump(mode="json"))
        assert first["calls"] == 1 and len(published) == 1 and set(carrier) == {"traceparent"}
        job = UUID(published[0])
        owner = tenant.worker_ledger(job)
        assert owner is not None
        worker_exporter = InMemorySpanExporter()
        worker = Telemetry(runtime.config, role="worker", exporter=worker_exporter)
        probe = Probe(wire)
        token = invocation.set(probe)
        span = worker.start("worker.delivery", root=True, parent=carrier["traceparent"])
        at = perf_counter()
        try:
            with binding(worker, span):
                correlate(job=job)
                resolved = await execute(job, Jobs(owner, guarded=True), tenant.cfg, runtime=offline)
                again = await execute(job, Jobs(owner, guarded=True), tenant.cfg, runtime=offline)
        finally:
            invocation.reset(token)
            terminal(span, "completed", perf_counter() - at)
            worker_spans = worker_exporter.get_finished_spans()
            worker.close()
        assert resolved != "not_claimed" and again == "not_claimed" and probe.calls == 2
        # Registries are intentionally separate. The experiment sums their dispatched observations.
        worker_metrics = worker.metrics.render().decode()
    return observed_case({"status": first["status"], "calls": first["calls"] + probe.calls}, label,
                         (*exporter.get_finished_spans()[start:], *worker_spans)), worker_metrics


async def tracing(root: Path) -> tuple[dict, str]:
    runtime, exporter, metrics_key = configured()
    rows = []
    worker_exposition = []
    canaries = [uuid4().hex for _ in range(2)]
    async with environment(root) as (app, ledger, tenant):
        app.state.telemetry = runtime
        project = provision(tenant, "Traces")
        small = provision(tenant, "Capacity", capacity="0", parent=project)
        body = {"prompt": canaries[0], "max_tokens": 12}
        issued = []
        for index in range(4):
            start = len(exporter.get_finished_spans())
            key = uuid4().hex if index < 3 else None
            first, _ = await exchange(app, project.key, tag="original-" + str(index), body=body, idempotency=key,
                                      headers=[("baggage", "untrusted=" + canaries[1])])
            assert first["status"] == 200 and first["calls"] == 1
            rows.append(observed_case(first, "original-" + str(index), exporter.get_finished_spans()[start:]))
            if key:
                issued.append(key)
        for index, key in enumerate(issued):
            start = len(exporter.get_finished_spans())
            first, _ = await exchange(app, project.key, tag=f"replay-{index}", body=body, idempotency=key)
            assert first["status"] == 200 and first["calls"] == 0 and first["replay"]
            rows.append(observed_case(first, f"replay-{index}", exporter.get_finished_spans()[start:]))
        previous = tenant.template
        tenant.template = BudgetPolicy(scope="b25-fixture", hard=HardPolicy(id="b25-reservations"))
        try:
            for label, key in (("budget-first", small.key), ("budget-second", small.key), ("unauthenticated", None)):
                start = len(exporter.get_finished_spans())
                result, _ = await exchange(app, key, tag=label, body=body)
                assert result["calls"] == 0 and result["status"] == (401 if key is None else 409)
                rows.append(observed_case(result, label, exporter.get_finished_spans()[start:]))
        finally:
            tenant.template = previous
        start = len(exporter.get_finished_spans())
        result = await disconnected(app, project)
        rows.append(observed_case(result, "disconnected-sse", exporter.get_finished_spans()[start:]))
        for index in range(2):
            result, scrape = await traced_worker(app, ledger, tenant, project.key, runtime, exporter, "worker-" + str(index))
            rows.append(result)
            worker_exposition.append(scrape)
        rows.extend(await retries_and_fallback(root, runtime, exporter))
        rows.append(await escalation(root, runtime, exporter))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            assert (await client.get("/metrics")).status_code == 404
            headers = {"Authorization": "Bearer " + metrics_key}
            response = await client.get("/metrics", headers=headers)
            assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        protected = [*canaries, *issued, metrics_key, project.key.token.get_secret_value(),
                     small.key.token.get_secret_value(), "Mock answer original-0."]
        data = response.text + "".join(worker_exposition) + json.dumps(rows) + "".join(
            span.to_json() for span in exporter.get_finished_spans())
        assert not any(value in data for value in protected)
        account_counts = counts(tenant)
    purposes: Counter[str] = Counter()
    for scrape in [response.text, *worker_exposition]:
        for item in selected(scrape, "provider_dispatches_total"):
            purposes[item.labels["purpose"]] += int(item.value)
    expected = {"original": 10, "retry": 2, "fallback": 1, "reference": 2, "judge": 2, "escalation": 1}
    sdk_calls = sum(row["calls"] for row in rows)
    assert purposes == expected and sdk_calls == sum(purposes.values()) == 18, (purposes, sdk_calls)
    runtime.close()
    return {"cases": rows, "sdk_calls": sdk_calls, "metric_dispatches": dict(purposes),
            "fixture_gateway_db": account_counts, "privacy": {"canaries": len(protected), "matches": 0},
            "scrape": {"unauthenticated": 404, "operator": 200},
            "worker_implementation": "actual durable claim and execute with mocked SDKs, independently measured registry",
            "worker_registry_exposition": worker_exposition}, response.text


async def cardinality() -> dict:
    from llm_cost_router.api.app import create_app

    runtime, _, _ = configured(traces=False)
    app = create_app(telemetry=runtime)
    before = sum(len(f.samples) for f in text_string_to_metric_families(runtime.metrics.render().decode()))
    values = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
        for _ in range(120):
            identifier = uuid4().hex
            values.append(identifier)
            result = await client.get("/unlisted/" + identifier, headers={"X-Request-ID": identifier, "X-Trace-ID": uuid4().hex,
                                                                          "Idempotency-Key": uuid4().hex})
            assert result.status_code == 404
    scrape = runtime.metrics.render().decode()
    assert not any(value in scrape for value in values)
    after = sum(len(f.samples) for f in text_string_to_metric_families(scrape))
    rows = selected(scrape, "http_requests_total")
    assert len(rows) == 1 and rows[0].value == 120
    return {"requests": 120, "initial_series": before, "final_series": after, "route_series": 1,
            "leaked_identifiers": 0, "workload": "non-inference paths and unique incoming correlation identities"}


async def history(root: Path) -> dict:
    telemetry, exporter, _ = configured()
    async with environment(root, versioned=True) as (app, _, tenant):
        left = provision(tenant, "History A")
        right = provision(tenant, "History B")
        seeds = controlled_history(app, tenant, left, right)
        store = tenant.services(left.actor(tenant)).learning
        now = datetime.now(UTC)
        window = Window(now - timedelta(hours=2), now, now, 100)
        measurements = []
        for _ in range(8):
            start = len(exporter.get_finished_spans())
            with binding(telemetry):
                result = read_history(store, window, origin="synthetic")
            spans = exporter.get_finished_spans()[start:]
            parent = next(span for span in spans if span.name == "history.read")
            assert len(result) == 42
            values = {name: sum((span.end_time - span.start_time) / 1e6 for span in spans if span.name == name)
                      for name in ("history.read", "history.query", "history.cohort")}
            measurements.append({"rows": parent.attributes["autopilot.count.rows"],
                                 "queries": parent.attributes["autopilot.count.queries"], **values})
        offline_profile = await b21.ranking(root)
    return {"backend": "SQLite", "scope_population": 42, "condition": "repeated warm disposable reads",
            "historic_fixture_rows": [row["matching_rows"] for row in seeds],
            "measurements": measurements,
            "summary": {key: observed_sample([row[key] for row in measurements])
                        for key in ("history.read", "history.query", "history.cohort")},
            "adaptive_fixture": offline_profile["metrics"]["timing"],
            "supported_upper_limit": 500, "p95_reported": False}


async def overhead(root: Path) -> dict:
    results: dict[str, dict[str, Any]] = {}
    async with environment(root) as (app, _, tenant):
        project = provision(tenant, "Overhead")
        for name, traces, metrics in (("disabled", False, False), ("metrics", False, True),
                                      ("tracing", True, False), ("combined", True, True)):
            telemetry, exporter, _ = configured(traces=traces, metrics=metrics)
            app.state.telemetry = telemetry if traces or metrics else None
            times = []
            started = process_time()
            for index in range(14):
                at = perf_counter()
                result, _ = await exchange(app, project.key, tag=f"observe-{index}")
                assert result["status"] == 200 and result["calls"] == 1
                if index >= 2:
                    times.append((perf_counter() - at) * 1000)
            cpu_ms = (process_time() - started) * 1000
            metric_rows = (sum(len(f.samples) for f in text_string_to_metric_families(telemetry.metrics.render().decode()))
                           if telemetry.metrics else 0)
            results[name] = {**observed_sample(times), "warmups": 2, "cpu_total_ms": cpu_ms,
                             "spans": len(exporter.get_finished_spans()), "metric_series": metric_rows}
            telemetry.close()
    baseline = results["disabled"]["median_ms"]
    for sample in results.values():
        sample["median_difference_ms"] = sample["median_ms"] - baseline
    return {"backend": "SQLite", "workload": "mocked OpenAI JSON through authenticated FastAPI, four sequential arms",
            "results": results, "limits": "one runner; timed per request; CPU includes warmups; no production claims"}
