"""Offline synthetic fault replay through the accounted ASGI gateway."""

import asyncio
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from typing import Any, cast
from uuid import UUID, uuid4

import httpx
import openai
from openai.types.chat import ChatCompletion
from openai.types.completion_usage import CompletionUsage, PromptTokensDetails
from starlette.concurrency import run_in_threadpool

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.benchmarking.fixtures import Probe, Stream, _openai, invocation
from llm_cost_router.benchmarking.metrics import Case, _latencies
from llm_cost_router.benchmarking.recovery import _binding, _cases
from llm_cost_router.benchmarking.runner import _fixtures_for, _scope, isolated_gateway
from llm_cost_router.core.exceptions import ProviderRateLimitError
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.cost.money import sum_known_amounts
from llm_cost_router.database.quality_audit import load_quality
from llm_cost_router.providers import OpenAIAdapter
from llm_cost_router.reliability.circuit import CircuitBreaker
from llm_cost_router.reliability.deadline import Deadline
from llm_cost_router.reliability.health import HealthMonitor
from llm_cost_router.reliability.policy import CircuitPolicy, ReliabilityPolicy, RetryPolicy
from llm_cost_router.reliability.retry import classify, retry_step
from llm_cost_router.reliability.runtime import Reliability
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.router import Router
from llm_cost_router.verification.policy import VerificationPolicy
from llm_cost_router.verification.recovery_policy import RecoveryPolicy

MODEL = "gpt-4o-mini"
KEY = ("openai", MODEL)


@dataclass(frozen=True)
class Fault:
    id: str
    order: tuple[str, ...]
    stream: bool = False


WORKLOAD = (
    Fault("success", ("success",)),
    Fault("connect-then-success", ("connect", "success")),
    Fault("rate-then-success", ("rate", "success")),
    Fault("persistent-server", ("server", "server")),
    Fault("authentication", ("authentication",)),
    Fault("invalid-request", ("invalid",)),
    Fault("timeout-then-success", ("timeout", "success")),
    Fault("retry-after-exhaustion", ("wait", "success")),
    Fault("with-missing-usage", ("unknown",)),
    Fault("stream-before-content", ("stream-first",), stream=True),
    Fault("stream-after-content", ("stream-partial",), stream=True),
)


class StalledStream(Stream):
    async def __aiter__(self):
        for event in self.events:
            yield event
        await asyncio.Future()


def _status(name: str) -> Exception:
    request = httpx.Request("POST", "https://offline.invalid/completions")
    if name == "connect":
        return openai.APIConnectionError(request=request)
    codes = {"rate": 429, "wait": 429, "server": 503, "authentication": 401, "invalid": 400}
    kinds = {429: openai.RateLimitError, 503: openai.InternalServerError,
             401: openai.AuthenticationError, 400: openai.BadRequestError}
    code = codes[name]
    response = httpx.Response(code, request=request, headers={"Retry-After": "10" if name == "wait" else "0"})
    return kinds[code]("Synthetic upstream failure", response=response, body=None)


def _sdk(fault: Fault, *, trial: tuple[asyncio.Event, asyncio.Event] | None = None):
    async def send(*, model: str, stream: bool = False, **kwargs):
        probe = invocation.get()
        action = fault.order[min(probe.calls, len(fault.order) - 1)]
        if trial is not None:
            trial[0].set()
            await trial[1].wait()
        if action == "timeout":
            probe.calls += 1
            await asyncio.Future()
        if action in ("stream-first", "stream-partial"):
            raw = cast(Stream, await _openai(model=model, stream=True, **kwargs))
            return StalledStream(raw.events[:1] if action == "stream-partial" else [])
        if action in ("success", "unknown"):
            raw_response = await _openai(model=model, stream=stream, **kwargs)
            if isinstance(raw_response, Stream):
                return raw_response
            raw = cast(ChatCompletion, raw_response)
            choice = raw.choices[0]
            answer = probe.case.answer
            prompt = probe.case.request.prompt or ""
            input_tokens = 16 + (len(prompt.encode("utf-8")) + 3) // 4
            output_tokens = max(1, len(answer) // 4)
            usage = CompletionUsage(prompt_tokens=input_tokens, completion_tokens=output_tokens,
                                    total_tokens=input_tokens + output_tokens,
                                    prompt_tokens_details=PromptTokensDetails(cached_tokens=0))
            return raw.model_copy(update={
                "usage": usage if action == "success" else None,
                "choices": [choice.model_copy(update={"message": choice.message.model_copy(update={"content": answer})})],
            })
        probe.calls += 1
        raise _status(action)
    return send


def _provider(app, fault: Fault, *, trial: tuple[asyncio.Event, asyncio.Event] | None = None) -> None:
    # The offline adapter has an inspectable single-call SDK transport. This
    # swap supplies that same stub to the owned-client path of the real adapter.
    mock_client = app.state.offline_openai_client
    adapter = OpenAIAdapter(api_key="offline-fixture", default_timeout=.45)
    adapter._client = mock_client
    mock_client.chat.completions.create = _sdk(fault, trial=trial)
    app.state.providers["openai"] = adapter


def _case(fault: Fault, request: CompletionRequest | None = None, *, answer: str = "fixture answer") -> Case:
    return Case(id=fault.id, task="question_answering", request=request or CompletionRequest(
        prompt="Summarize the synthetic test request.", system_instruction="Use text.", stream=fault.stream,
    ), answer=answer)


async def _invoke(app, ledger, case: Case, *, cancel_backoff: bool = False) -> dict[str, Any]:
    probe = Probe(case)
    state = _scope()
    state.setdefault("state", {})
    first = True
    status = None
    response: list[bytes] = []
    start = perf_counter()
    done = None

    async def receive():
        nonlocal first
        if not first:
            await asyncio.Future()
        first = False
        return {"type": "http.request", "body": case.request.model_dump_json().encode(), "more_body": False}

    async def send(message):
        nonlocal status, done
        if message["type"] == "http.response.start":
            status = message["status"]
        elif message["type"] == "http.response.body":
            response.append(message.get("body", b""))
            if not message.get("more_body"):
                done = perf_counter()

    token = invocation.set(probe)
    try:
        async with asyncio.timeout(5):
            if cancel_backoff:
                task = asyncio.create_task(app(state, receive, send))
                try:
                    while not state["state"].get("provider_retries") and not task.done():
                        await asyncio.sleep(.001)
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                finally:
                    if not task.done():
                        task.cancel()
            else:
                await app(state, receive, send)
    finally:
        invocation.reset(token)

    runtime = getattr(app.state, "reliability", None)
    emitted = [part for part in response if part]
    if case.request.stream:
        payload = json.loads(emitted[-1].splitlines()[1].removeprefix(b"data: ")) if emitted else {}
    else:
        payload = json.loads(b"".join(emitted)) if emitted else {}
    finished = perf_counter()
    identity = probe.accounting_id
    accounting = None
    attempts: list[dict] = []
    audit = {}
    if identity is not None:
        accounting = await run_in_threadpool(aggregate_request, ledger, identity)
        _, rows = await run_in_threadpool(ledger.snapshot, identity)
        attempts = [
            {"id": row.id, "purpose": row.purpose, "provider": row.provider, "model": row.requested_model,
             "predecessor": row.predecessor_id, "status": row.status, "known_charge_usd": (row.evidence or {}).get("total"),
             "timeout_boundary": (row.evidence or {}).get("timeout_boundary")} for row in rows
        ]
        audit = {r.slot: r.payload.get("reason") for r in await run_in_threadpool(load_quality, ledger.sessions, identity)}
    if probe.calls != (accounting.counts.potentially_dispatched if accounting and accounting.counts else 0):
        raise RuntimeError("Synthetic provider invocations do not match financial dispatch records.")
    return {
        "case": case.id, "http": status, "error": payload.get("error_code"), "cancelled": cancel_backoff and not emitted,
        "deltas": sum(part.startswith(b"event: delta") for part in emitted),
        "output_observed": bool(payload.get("output") or payload.get("outcome") == "completed"),
        "provider_invocations": probe.calls, "attempts": attempts, "audit_reasons": audit,
        "financial": accounting.model_dump(mode="json") if accounting is not None else None,
        "retry": [asdict(step) for step in state["state"].get("provider_retries", [])],
        "health": asdict(runtime.snapshot(KEY, adapter=True, credential=True)) if runtime else None,
        "timing_ms": {"app_total": (finished - start) * 1000,
                      "through_body": (done - start) * 1000 if done else None},
    }


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    results = [row for row in rows if row["financial"] is not None]
    purposes: Counter[str] = Counter(a["purpose"] for r in rows for a in r["attempts"])
    by_purpose: dict[str, Decimal] = {}
    for row in rows:
        for attempt in row["attempts"]:
            if attempt["known_charge_usd"] is not None:
                purpose = attempt["purpose"]
                by_purpose[purpose] = by_purpose.get(purpose, Decimal(0)) + Decimal(attempt["known_charge_usd"])
    count = sum(row["financial"]["total"] is not None for row in results)
    return {
        "requests": len(rows), "completed": sum(r["output_observed"] for r in rows),
        "terminal_failures": sum(not r["output_observed"] for r in rows),
        "deadline_failures": sum(r["error"] in ("PROVIDER_TIMEOUT", "EXECUTION_DEADLINE_EXCEEDED") for r in rows),
        "provider_invocations": sum(r["provider_invocations"] for r in rows), "purposes": dict(purposes),
        "retry_successes": sum(r["output_observed"] and any(a["purpose"] == "retry" for a in r["attempts"]) for r in rows),
        "retry_decisions": dict(Counter(s["reason"] for r in rows for s in r["retry"])),
        "known_by_purpose_usd": dict(by_purpose),
        "known_subtotal_usd": sum_known_amounts([Decimal(r["financial"]["known_subtotal"]) for r in results
                                                 if r["financial"]["known_subtotal"] is not None]),
        "fully_accounted_requests": count,
        "complete_population_known": count == len(rows),
        "unknown_cost_attempts": sum(r["financial"]["counts"]["unpriced"] for r in results),
        "health_statuses": dict(Counter(r["health"]["status"] for r in rows if r["health"])),
        "timing_ms": {name: _latencies([r["timing_ms"][name] for r in rows]) for name in ("app_total", "through_body")},
    }


def _overhead(policy: ReliabilityPolicy) -> dict[str, Any]:
    breaker = CircuitBreaker(policy.circuit)
    monitor = HealthMonitor(1, 2)
    failure = classify(ProviderRateLimitError("Synthetic", upstream_status=429))
    identity = uuid4()
    permit = breaker.acquire(KEY)
    actions = {
        "deadline": lambda: Deadline.after(2).remaining(),
        "retry_eligibility": lambda: retry_step(policy.retry, identity, failure, 1, 2, draw=lambda: .5),
        "circuit_admission": lambda: breaker.acquire(KEY),
        "circuit_update": lambda: breaker.record(permit, "success"),
        "health_update": lambda: monitor.observe(KEY, uuid4(), "success", "synthetic_fixture", MODEL, 1),
    }
    timings = {}
    for name, operation in actions.items():
        samples = []
        for _ in range(80):
            mark = perf_counter()
            operation()
            samples.append((perf_counter() - mark) * 1000)
        timings[name] = _latencies(samples)
    return timings


@dataclass
class OffsetClock:
    offset: float = 0

    def __call__(self):
        return perf_counter() + self.offset


async def experiment(root: Path) -> dict[str, Any]:
    policy = ReliabilityPolicy(
        id="b15-controlled-faults", foreground_seconds=2, attempt_seconds=.19, stream_total_seconds=.38,
        first_content_seconds=.075, stream_idle_seconds=.075,
        retry=RetryPolicy(max_attempts=2, allowed=("connection", "rate_limited", "unavailable", "timeout"),
                          allow_ambiguous_dispatch=True, base_seconds=.02, max_wait_seconds=.2, jitter="none"),
        circuit=CircuitPolicy(enabled=True, failure_threshold=3, cooldown_seconds=3),
    )
    result = {}
    controls = {}
    async with isolated_gateway(_fixtures_for({MODEL, "gpt-4o", "claude-sonnet-5"}), .45, root) as (app, ledger):
        app.state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), MODEL)))
        app.state.offline_openai_client = app.state.providers["openai"]._client
        for enabled in (False, True):
            evidence = []
            for fault in WORKLOAD:
                _provider(app, fault)
                app.state.reliability = Reliability(policy, origin="synthetic_fixture") if enabled else None
                evidence.append(await _invoke(app, ledger, _case(fault)))
            result["enabled" if enabled else "baseline"] = {"metrics": _metrics(evidence), "cases": evidence}

        # Use one deployment and one breaker across the sequence. Advance an
        # injected clock to release the cooldown without changing wall time.
        circuit_policy = policy.model_copy(update={
            "circuit": CircuitPolicy(enabled=True, failure_threshold=1, cooldown_seconds=3),
        })
        clock = OffsetClock()
        app.state.reliability = Reliability(circuit_policy, clock=clock, origin="synthetic_fixture")
        server = Fault("server", ("server",))
        _provider(app, server)
        controls["circuit_opening"] = await _invoke(app, ledger, _case(server))
        controls["open_rejection"] = await _invoke(app, ledger, _case(server))
        clock.offset += 4
        controls["failed_trial"] = await _invoke(app, ledger, _case(server))
        clock.offset += 4
        success = Fault("successful-trial", ("success",))
        started, release = asyncio.Event(), asyncio.Event()
        _provider(app, success, trial=(started, release))
        trial = asyncio.create_task(_invoke(app, ledger, _case(success)))
        async with asyncio.timeout(4):
            await started.wait()
            controls["concurrent_trial_blocked"] = await _invoke(app, ledger, _case(success))
            release.set()
            controls["successful_trial"] = await trial

        cancel = Fault("cancel-backoff", ("rate", "success"))
        cancel_policy = policy.model_copy(update={"retry": policy.retry.model_copy(update={"base_seconds": .15})})
        app.state.reliability = Reliability(cancel_policy, origin="synthetic_fixture")
        _provider(app, cancel)
        controls["cancel_backoff"] = await _invoke(app, ledger, _case(cancel), cancel_backoff=True)

        app.state.reliability = Reliability(policy, origin="synthetic_fixture")
        _provider(app, WORKLOAD[0])
        def storage_failure(*_args):
            raise RuntimeError("Mock store failure.")
        app.state.reliability.health.observe = storage_failure
        controls["health_store_failure"] = await _invoke(app, ledger, _case(WORKLOAD[0]))

        app.state.reliability = Reliability(policy.model_copy(update={"verification_seconds": .075}), origin="synthetic_fixture")
        judge_client = app.state.providers["anthropic"]._client
        async def stalled_judge(**_kwargs):
            invocation.get().calls += 1
            await asyncio.Future()
        judge_client.messages.create = stalled_judge
        controls["background_expiry"] = await _invoke(app, ledger, _case(
            WORKLOAD[0], CompletionRequest(prompt="Summarize the synthetic test request."),
        ))

        fixture = _cases(root)[0]
        app.state.verification_mode = "selective"
        app.state.verification_origin = "synthetic_fixture"
        app.state.verification_policy = VerificationPolicy(id="b15-bound", population="synthetic-fixture",
                                                           default_scope="required", local_cases=(_binding(fixture),))
        app.state.recovery_policy = RecoveryPolicy(id="b15-recovery-bound", candidates=("gpt-4o",))
        app.state.reliability = Reliability(policy.model_copy(update={"recovery_seconds": .000001}), origin="synthetic_fixture")
        controls["recovery_expiry"] = await _invoke(app, ledger, _case(WORKLOAD[0], fixture.case.request, answer=fixture.original))

    source = [asdict(fault) for fault in WORKLOAD]
    example = _case(WORKLOAD[0])
    manifest = {"faults": source, "model": MODEL, "request": example.request.model_dump(mode="json"), "answer": example.answer}
    return {
        "version": "b15-synthetic-transport-v1", "origin": "synthetic_fixture", "faults": source,
        "workload_manifest": manifest, "workload_sha256": sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "policy": policy.model_dump(mode="json"), "policy_fingerprint": policy.fingerprint,
        "results": result, "controls": controls, "local_overhead_ms": _overhead(policy),
    }


def serialize(value: object) -> str:
    if isinstance(value, (Decimal, UUID)):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Unexpected artifact type {type(value).__name__}.")
