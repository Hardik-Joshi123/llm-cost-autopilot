"""Run both baseline policies through an isolated, strict ASGI gateway."""

import asyncio
from collections.abc import Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, event
from starlette.concurrency import run_in_threadpool
from starlette.types import Message, Scope

from llm_cost_router.api.app import create_app
from llm_cost_router.benchmarking.fixtures import Probe, invocation, offline_adapters
from llm_cost_router.benchmarking.metrics import BenchmarkConfig, Case, Policy, Sample, Workload, comparisons, metrics
from llm_cost_router.classifier.heuristic import HeuristicClassifier
from llm_cost_router.cost.activation import PricingConfiguration
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.database.session import get_session_factory
from llm_cost_router.database.routing_decisions import load_decision
from llm_cost_router.models.capabilities import effective_capabilities
from llm_cost_router.models.registry import get_model
from llm_cost_router.router.config import RoutingConfig, load_routing_config
from llm_cost_router.router.router import Router
from llm_cost_router.storage.db import init_db, temporary_database_path
from llm_cost_router.verification.verifier import JUDGE_MODEL_ID

_SYNTHETIC_TERMS = {
    "openai": ("2", "8"), "anthropic": ("4", "12"), "gemini": ("1", "6"),
}
_EFFECTIVE = datetime(2020, 1, 1, tzinfo=UTC)


class IsolatedLedger(ProviderCallLedger):
    def create_request(self, request_id: str, trace_id: str) -> UUID:
        identity = super().create_request(request_id, trace_id)
        invocation.get().accounting_id = identity
        return identity


def _fixtures_for(models: set[str]) -> PricingConfiguration:
    synthetic = []
    execution = []
    for alias in sorted(models):
        model = get_model(alias)
        if model.provider not in _SYNTHETIC_TERMS:
            raise ValueError("The offline benchmark supports registered cloud text models.")
        input_rate, output_rate = _SYNTHETIC_TERMS[model.provider]
        conditions = {"service_tier": "standard", "region": "global", "channel": "direct", "modality": "text",
                      "speed": "standard"}
        provider = {"provider": model.provider, "native_model": model.provider_model_name}
        synthetic.append({
            **provider, "id": f"synthetic-v1-{alias}", "conditions": conditions, "verification": "operator_configured",
            "rates": {"standard_input": input_rate, "standard_output": output_rate, "cached_input": "0.25",
                      "cache_write_5m": "6", "cache_write_1h": "8"},
            "provenance": "B07 synthetic benchmark fixture", "effective_from": _EFFECTIVE,
            "application_approved_at": _EFFECTIVE,
        })
        execution.append({**provider, "context": {**conditions, "execution": "cloud_api"}})
    return PricingConfiguration.model_validate({"records": synthetic, "executions": execution})


def _migrate(engine: Engine, project_root: Path) -> None:
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "src/llm_cost_router/database/migrations"))
    config.attributes["configure_logger"] = False
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")


def _scope() -> Scope:
    return {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "root_path": "", "path": "/v1/completions",
        "raw_path": b"/v1/completions", "query_string": b"", "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1), "server": ("offline.invalid", 80),
    }


def _response(body: bytes, is_sse: bool) -> tuple[dict[str, Any], str | None]:
    if not body:
        return {}, None
    if not is_sse:
        payload = json.loads(body)
        return payload, payload.get("output")
    text = []
    end = {}
    for packet in body.decode().strip().split("\n\n"):
        event, data = packet.split("\n", 1)
        content = json.loads(data.removeprefix("data: "))
        if event == "event: delta":
            text.append(content["delta"])
        else:
            end = content
    return end, "".join(text)


async def _sample(
    app, ledger: IsolatedLedger, case: Case, policy: Policy, repetition: int, timeout: float,
    *, routing_evidence: dict[str, Any] | None = None,
) -> Sample:
    text = case.request.prompt
    if text is None:
        text = "\n".join(f"{item.role.value}: {item.content}" for item in case.request.messages or [])
    model, _ = app.state.router.route(app.state.classifier.classify(text))
    supported = effective_capabilities(model.capabilities, app.state.providers[model.provider].get_capabilities())
    fields = {
        "case_id": case.id, "policy": policy, "repetition": repetition, "model": model.id,
        "native_model": model.provider_model_name, "streaming": case.request.stream,
    }
    if set(case.required) - supported:
        return Sample.model_validate({**fields, "eligible": False, "outcome": "unsupported"})

    probe = Probe(case)
    token = invocation.set(probe)
    body = case.request.model_dump_json(exclude_none=True).encode()
    received = False
    response_parts = []
    first_delta = foreground_end = None
    status = None
    is_sse = False
    started = monotonic()

    async def receive() -> Message:
        nonlocal received
        if received:
            await asyncio.Future()
        received = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: Message) -> None:
        nonlocal first_delta, foreground_end, status, is_sse
        timestamp = monotonic()
        if message["type"] == "http.response.start":
            status = message["status"]
            is_sse = dict(message["headers"]).get(b"content-type", b"").startswith(b"text/event-stream")
        elif message["type"] == "http.response.body":
            part = message.get("body", b"")
            response_parts.append(part)
            if first_delta is None and is_sse and part.startswith(b"event: delta\n"):
                first_delta = timestamp
            if not message.get("more_body"):
                foreground_end = timestamp

    timed_out = False
    scope = _scope()
    try:
        async with asyncio.timeout(timeout):
            await app(scope, receive, send)
    except TimeoutError:
        timed_out = True
    finally:
        invocation.reset(token)
    finished = monotonic()
    charge = await run_in_threadpool(aggregate_request, ledger, probe.accounting_id) if probe.accounting_id else None
    if probe.calls != (charge.counts.potentially_dispatched if charge and charge.counts else 0):
        raise RuntimeError("Synthetic invocation count differs from strict ledger coverage.")
    if charge is not None and charge.verification == "failed":
        raise RuntimeError("The synthetic verification workflow failed. Comparison artifacts cannot be published.")
    payload, output = ({}, None) if timed_out else _response(b"".join(response_parts), is_sse)
    error = payload.get("error_code")
    if routing_evidence is not None:
        state = scope.get("state", {})
        decision = state.get("routing_decision")
        if decision is not None:
            if decision.execution_target is not None:
                fields.update(model=decision.execution_target.alias, native_model=decision.execution_target.identity.native_model)
            else:
                fields.update(model="", native_model="")
            if probe.accounting_id:
                durable = await run_in_threadpool(load_decision, ledger.sessions, probe.accounting_id)
                if durable != decision:
                    raise RuntimeError("Offline decision differs from the committed original attempt.")
            routing_evidence.update(
                decision=decision.model_dump(mode="json"), timing_ms=state.get("routing_timings", {}),
                upstream_invocations=probe.calls,
            )
    eligible = error != "UNSUPPORTED_CAPABILITY"
    if timed_out or error == "PROVIDER_TIMEOUT":
        outcome = "timeout"
    elif not eligible:
        outcome = "unsupported"
    elif error == "NO_VIABLE_ROUTE" and routing_evidence is not None:
        outcome = "policy_blocked"
    elif error is not None:
        outcome = "provider_error"
    else:
        outcome = payload.get("outcome") or ("incomplete_stream" if is_sse else "failed")
        if is_sse and outcome == "incomplete":
            outcome = "incomplete_stream"
    return Sample.model_validate({
        **fields, "ledger_id": probe.accounting_id, "http_status": status, "eligible": eligible, "outcome": outcome,
        "correct": (output == case.expected) if case.expected is not None and outcome in ("completed", "truncated") else None,
        "foreground_ms": (foreground_end - started) * 1000 if foreground_end is not None else None,
        "elapsed_ms": (finished - started) * 1000, "first_delta_ms": (first_delta - started) * 1000 if first_delta else None,
        "adapter_ms": payload.get("latency_ms"),
        "background_wait_ms": (finished - foreground_end) * 1000 if foreground_end is not None
        and charge is not None and charge.verification not in (None, "not_required") else None,
        "charge": charge,
    })


@asynccontextmanager
async def isolated_gateway(pricing: PricingConfiguration, timeout: float, project_root: Path):
    app = create_app()
    app.state.classifier = HeuristicClassifier()
    app.state.providers = offline_adapters(timeout)
    app.state.pricing_registry = pricing.build_registry(PricingRegistry(records=()))
    app.state.pricing_config = pricing
    # Intentionally use the ASGI routes with injected infrastructure. Running
    # production lifespan would create owned SDK clients and open user storage.
    with TemporaryDirectory(prefix="b07-benchmark-") as workspace:
        legacy_path = Path(workspace) / "legacy.db"
        engine = create_engine(f"sqlite:///{Path(workspace) / 'ledger.db'}")

        @event.listens_for(engine, "connect")
        def sqlite_foreign_keys(connection, _record):
            connection.execute("PRAGMA foreign_keys=ON")

        try:
            await run_in_threadpool(init_db, legacy_path)
            await run_in_threadpool(_migrate, engine, project_root)
            ledger = IsolatedLedger(get_session_factory(engine))
            app.state.provider_ledger = ledger
            with temporary_database_path(legacy_path):
                yield app, ledger
        finally:
            await run_in_threadpool(engine.dispose)


async def run_benchmark(
    workload: Workload, checksum: str, config: BenchmarkConfig, *, project_root: Path,
) -> dict[str, Any]:
    routing_path = project_root / "config/routing.yaml"
    routing = load_routing_config(routing_path)
    fixed = RoutingConfig(routing=dict.fromkeys(routing.routing, config.fixed_model))
    aliases = {*routing.routing.values(), config.fixed_model, JUDGE_MODEL_ID}
    pricing = _fixtures_for(aliases)
    settings_hash = sha256(pricing.model_dump_json().encode()).hexdigest()
    by_policy: dict[Policy, list[Sample]] = {}
    async with isolated_gateway(pricing, config.timeout_seconds, project_root) as (app, ledger):
        registry = app.state.pricing_registry
        policies: tuple[tuple[Policy, RoutingConfig], ...] = (("fixed", fixed), ("routing", routing))
        for label, policy in policies:
            app.state.router = Router(policy)
            semaphore = asyncio.Semaphore(config.concurrency)

            async def run_case(case: Case, repeat: int, policy: Policy = label) -> Sample:
                async with semaphore:
                    return await _sample(app, ledger, case, policy, repeat, config.timeout_seconds)

            async with asyncio.TaskGroup() as tasks:
                scheduled = [tasks.create_task(run_case(case, repeat))
                             for repeat in range(1, config.repetitions + 1) for case in workload.cases]
            by_policy[label] = [task.result() for task in scheduled]
    full, known = comparisons(by_policy["fixed"], by_policy["routing"])
    return {
        "benchmark_version": "b07-v1", "run_id": uuid4().hex, "recorded_at": datetime.now(UTC).isoformat(),
        "workload": {"version": workload.version, "sha256": checksum},
        "configuration": config.model_dump(mode="json"),
        "policies": {"fixed": fixed.routing, "routing": routing.routing, "classifier": "HeuristicClassifier",
                     "routing_sha256": sha256(routing_path.read_bytes()).hexdigest()},
        "models": {alias: {"provider": get_model(alias).provider, "native_model": get_model(alias).provider_model_name}
                   for alias in sorted(aliases)},
        "pricing": {"sha256": settings_hash, "records": [item.model_dump(mode="json") for item in registry.records]},
        "metrics": {name: metrics(samples) for name, samples in by_policy.items()},
        "comparison": {"all_requested": full.model_dump(mode="json"), "matched_complete": known.model_dump(mode="json")},
        "samples": [sample.model_dump(mode="json") for samples in by_policy.values() for sample in samples],
        "limitations": [
            "Offline synthetic usage, rates, answers and delay. No inference, invoice, quality or production-latency evidence.",
            "Only synthetic known-cost matched cases can produce a subset comparison.",
            "Foreground time ends at the final ASGI body. Verification wait is measured until ASGI returns.",
        ],
    }


def _serialize(value: object) -> str:
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError("Unexpected benchmark artifact value.")


def write_artifacts(run: Mapping[str, Any], directory: Path) -> Path:
    identity = UUID(hex=run["run_id"])
    target = directory / f"b07-{identity.hex}"
    target.mkdir(parents=True, exist_ok=False)
    (target / "run.json").write_text(json.dumps(run, indent=2, default=_serialize) + "\n", encoding="utf-8")
    lines = [
        "# B07 offline baseline", "",
        "Synthetic SDK responses, usage, prices and timing. This run provides no evidence of real provider savings or latency.",
        "", f"Workload `{run['workload']['version']}` and SHA-256 `{run['workload']['sha256']}`.", "",
        "| Policy | Requested | Eligible | Attempted | Completed | Complete accounting | Known subtotal USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, summary in run["metrics"].items():
        subtotal = summary["known_subtotal"]
        lines.append(
            f"| {name} | {summary['requested']} | {summary['eligible']} | {summary['attempted']} | "
            f"{summary['completed']} | {summary['complete_accounting']} | {subtotal if subtotal is not None else 'unknown'} |"
        )
    full, matched = run["comparison"]["all_requested"], run["comparison"]["matched_complete"]
    lines.extend([
        "", f"Full comparison status **{full['status']}**. The priced matched subset covers "
        f"{matched['matched']} of {matched['requested']} case repetitions.",
        "", "Fixture outcomes and financial results are deterministic. Timings and ledger IDs are measured per run.",
        "", "See `run.json` for per-case results, policy configuration, rates, and latency.",
    ])
    (target / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
