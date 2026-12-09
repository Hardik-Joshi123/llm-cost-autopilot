"""Reproduce B18 financial operations using isolated migrations and mock SDKs."""

import asyncio
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from threading import Barrier
from time import perf_counter
from uuid import UUID
from unittest.mock import patch

from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import select

from llm_cost_router import settings
from llm_cost_router.api.idempotency import RequestIdempotency
from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.benchmarking.fixtures import Probe, invocation
from llm_cost_router.benchmarking.metrics import Case, _latencies
from llm_cost_router.benchmarking.recovery import _binding, _cases, _sdk as recovery_sdk
from llm_cost_router.benchmarking.reliability import MODEL, Fault, _provider
from llm_cost_router.benchmarking.runner import _fixtures_for, _scope, isolated_gateway
from llm_cost_router.benchmarking.verification import Fixture, _policies, _sdk_for
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.cost.budget import Budgets
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError, ReservationProposal, proposal_for
from llm_cost_router.cost.calculation import calculate_actual_cost
from llm_cost_router.cost.estimation import estimate_cost
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.cost.money import sum_known_amounts
from llm_cost_router.cost.reconciliation import apply_correction, evidence_input, fingerprint
from llm_cost_router.database.ledger_models import AccountingRequest, ProviderCall
from llm_cost_router.evaluation.judge import JudgeEnvironment
from llm_cost_router.models.registry import MODEL_REGISTRY, get_model
from llm_cost_router.providers.interface import ProviderRequest
from llm_cost_router.reliability.fallback import FallbackPolicy
from llm_cost_router.reliability.policy import ReliabilityPolicy, RetryPolicy
from llm_cost_router.reliability.runtime import Reliability
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.router import Router
from llm_cost_router.verification.policy import VerificationPolicy
from llm_cost_router.verification.recovery_policy import RecoveryPolicy
from llm_cost_router.verification.selective import SelectiveVerification
from llm_cost_router.workers.payload import PayloadCipher
from llm_cost_router.workers.publisher import Publisher
from llm_cost_router.workers.repository import Jobs
from llm_cost_router.workers.runtime import execute
from llm_cost_router.workers.scheduling import Scheduling

DATE = datetime(2026, 12, 4, tzinfo=UTC)
ALT = "claude-sonnet-5"
ALIASES = {MODEL, "gpt-4o", ALT}


def setup(ledger, scope, capacity="10", *, clock=lambda: DATE):
    budget = Budgets(ledger.sessions, scope, clock=clock)
    identity = budget.create(policy="b18-synthetic-usd")
    period = budget.add_period(DATE, DATE + timedelta(days=1), Decimal(capacity))
    return budget, identity, period


def balance_data(repo, period):
    balance, rows = repo.inspect(period)
    return {
        **asdict(balance), "available": balance.available, "raw_available": balance.raw_available,
        "actual_overrun": balance.actual_overrun, "commitment_overrun": balance.commitment_overrun,
        "reconstructed": repo.verify_balance(period),
        "reservations": [{
            "id": x.id, "attempt": x.attempt_id, "amount": x.amount, "usd": x.known,
            "remaining": x.remaining, "state": x.state, "reason": x.reason, "correction": x.correction_id,
            "proposal": x.proposal,
        } for x in rows],
    }


def synthetic_proposal(amount):
    return ReservationProposal(provider="openai", model=MODEL, method="buffered_text_v1", price_id="synthetic-v1",
                               amount=Decimal(amount), expected=Decimal(amount), input_tokens=100, output_cap=100)


def acquired(ledger, amount, *, parent=None):
    parent = parent or ledger.create_request("synthetic-request", "synthetic-trace")
    identity = ledger.prepare_attempt(parent, purpose="original", provider="openai", requested_model=MODEL,
                                      reservation=synthetic_proposal(amount))
    return parent, identity


def charge(amount):
    return AttemptEvidence(status="completed", currency="USD", charge_status="calculated", total=Decimal(amount))


def timed(samples, fn, *args, **kwargs):
    mark = perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        samples.append((perf_counter() - mark) * 1000)


def export(name, manifest, observations, metrics):
    return {
        "version": f"b18-{name}-v1", "manifest": manifest,
        "manifest_sha256": sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "environment": "Disposable file-backed SQLite (foreign keys on), Windows; synthetic usage and USD prices",
        "cases": observations, "metrics": metrics,
    }


async def reservations(root: Path) -> dict:
    times: dict[str, list[float | None]] = defaultdict(list)
    results: list[dict] = []
    pricing = _fixtures_for({MODEL})
    async with isolated_gateway(pricing, 1, root) as (app, fixture):
        for limit, unit in (("10", "4"), ("1e-35", "4e-36")):
            tick = [DATE]
            repo, identity, period = setup(fixture, f"reserve-{len(results)}", limit, clock=lambda: tick[0])
            ledger = ProviderCallLedger(fixture.sessions, budgets=repo)
            parents = [ledger.create_request("synthetic", "trace") for _ in range(3)]
            gate = Barrier(3)

            def contend(parent):
                gate.wait(10)
                try:
                    return timed(times["competing_acquire"], acquired, ledger, unit, parent=parent)
                except BudgetAdmissionError as exc:
                    return exc.reason

            with ThreadPoolExecutor(max_workers=3) as pool:
                outcomes = list(pool.map(contend, parents))
            accepted = [row for row in outcomes if isinstance(row, tuple)]
            assert len(accepted) == 2 and outcomes.count("capacity_unavailable") == 1
            initial = balance_data(repo, period)
            _, attempt = accepted[0]
            with ledger.sessions.begin() as session:
                call = session.get(ProviderCall, attempt)
                assert call is not None
                duplicate = timed(times["duplicate"], repo.reserve, session, call, synthetic_proposal(unit))
                try:
                    repo.reserve(session, call, synthetic_proposal("0"))
                except BudgetAdmissionError as exc:
                    conflict = exc.reason
                else:
                    raise AssertionError("Conflicting reservation was accepted")
            ledger.mark_dispatched(attempt)
            timed(times["settle"], ledger.finalize, attempt, charge(str(Decimal(unit) * Decimal(".75"))))
            final = timed(times["reconstruct"], balance_data, repo, period)
            for _ in range(12):
                timed(times["budget_resolution"], repo.current)
            request = ProviderRequest(prompt="synthetic operation", model=MODEL, max_tokens=16)
            model = get_model(MODEL)
            registry = app.state.pricing_registry
            quote = estimate_cost(model, request, registry=registry, context=pricing.context_for("openai", MODEL), at=DATE)
            for _ in range(40):
                timed(times["proposal"], proposal_for, quote, request)
            try:
                proposal_for(None, request)
            except BudgetAdmissionError as exc:
                missing_estimate = exc.reason
            else:
                raise AssertionError("Unknown cost was accepted")
            edge = acquired(ledger, str(final["available"]))
            assert ledger.finalize(edge[1], AttemptEvidence(status="not_dispatched"))
            rollback = ledger.create_request("rollback", "trace")
            reserve_operation = repo.reserve

            def rollback_after_writes(*args):
                reserve_operation(*args)
                raise RuntimeError("deliberate fixture rollback")

            try:
                with patch.object(repo, "reserve", side_effect=rollback_after_writes):
                    acquired(ledger, "0", parent=rollback)
            except RuntimeError:
                pass
            snapshot = ledger.snapshot(rollback)
            assert snapshot is not None and snapshot[0].attempt_count == 0
            next_period = repo.add_period(DATE + timedelta(days=1), DATE + timedelta(days=2), Decimal(limit))
            tick[0] += timedelta(days=1)
            new_request, new_attempt = acquired(ledger, unit)
            assert repo.current()[0] == next_period and repo.verify_balance(next_period)
            results.append({
                "scope": repo.scope, "budget": identity, "period": period, "next_period": next_period,
                "competing": outcomes, "initial": initial, "duplicate": duplicate, "conflict": conflict,
                "after_settlement": final, "boundary_attempt": edge[1], "missing_estimate": missing_estimate,
                "next_request": new_request, "next_attempt": new_attempt,
            })
    return export("reservations", {"competing": [["10", "4", 3], ["1e-35", "4e-36", 3]],
                                    "basis": "fixed synthetic proposals with one .75x settlement"},
                  results, {"contenders": 6, "accepted": 4, "denied": 2, "sdk_invocations": 0,
                            "local_ms": {k: _latencies(v) for k, v in times.items()}})


async def reconciliation(root: Path) -> dict:
    times: dict[str, list[float | None]] = defaultdict(list)
    results = []
    cases = ("below", "equal", "above_commitment", "above_actual", "missing_usage", "missing_returned_price",
             "partial", "release", "interrupted", "late_correction")
    async with isolated_gateway(_fixtures_for({MODEL}), 1, root) as (app, fixture):
        for name in cases:
            repo, identity, period = setup(fixture, name)
            ledger = ProviderCallLedger(fixture.sessions, budgets=repo)
            parent, attempt = acquired(ledger, "4")
            if name in ("above_commitment", "above_actual"):
                acquired(ledger, "4")
            if name != "release":
                ledger.mark_dispatched(attempt, DATE)
            correction = None
            terminal = {
                "below": charge("3"), "equal": charge("4"), "above_commitment": charge("7"),
                "above_actual": charge("12"), "missing_usage": AttemptEvidence(status="timeout", charge_status="missing_usage"),
                "missing_returned_price": AttemptEvidence(status="completed", charge_status="unresolved_pricing"),
                "partial": AttemptEvidence(status="completed", currency="USD", charge_status="partial", subtotal=Decimal("3")),
                "release": AttemptEvidence(status="not_dispatched"),
            }.get(name)
            if name == "late_correction":
                registry = app.state.pricing_registry
                ctx = app.state.pricing_config.context_for("openai", MODEL)
                terminal = AttemptEvidence.capture(
                    "completed", calculate_actual_cost("openai", MODEL, MODEL, None, registry=registry,
                                                        context=ctx, started_at=DATE), None, received_response=True,
                    outcome="completed", provider_response_id="synthetic-charge",
                )
            if terminal is not None:
                operation = "release" if name == "release" else "settle"
                timed(times[operation], ledger.finalize, attempt, terminal)
                timed(times["duplicate_terminal"], ledger.finalize, attempt, terminal)
            observed = balance_data(repo, period)
            if name == "late_correction":
                snapshot = ledger.snapshot(parent)
                assert snapshot is not None
                row = snapshot[1][0]
                assert row.evidence and row.evidence["price"] and fingerprint(row)
                later = DATE + timedelta(days=1)
                repo.revise(period, capacity=Decimal(10), revision=1, close=True)
                repo.add_period(later, later + timedelta(days=1), Decimal(5))
                usage = evidence_input.validate_python({
                    "kind": "external_usage", "source": "synthetic-export", "evidence_id": "later-001", "observed_at": later,
                    "accounting_id": parent, "provider": "openai", "receipt": "synthetic-charge", "native_model": MODEL,
                    "dispatched_at": DATE, "input_tokens": 150, "output_tokens": 20, "cached_read": 0,
                    "cache_creation": 0,
                })
                correction = timed(times["correct"], apply_correction, ledger, usage, approved_by="synthetic-reviewer")
                assert apply_correction(ledger, usage, approved_by="synthetic-reviewer") == correction
            if not repo.reconcile(attempt):
                raise AssertionError("Attempt lost its reservation")
            final = timed(times["reconstruct"], balance_data, repo, period)
            assert final["reconstructed"]
            results.append({"case": name, "budget": identity, "period": period, "attempt": attempt, "before_correction": observed,
                            "after": final, "correction": correction, "sdk_invocations": 0})
    return export("reconciliation", {"cases": cases, "reservation": "4", "capacity": "10"}, results,
                  {"cases": len(results), "sdk_invocations": 0,
                   "states": dict(Counter(next(row["state"] for row in r["after"]["reservations"] if row["attempt"] == r["attempt"])
                                          for r in results)),
                   "local_ms": {k: _latencies(v) for k, v in times.items()}})


GATEWAY_CASES = ("original", "denied", "retry", "retry-denied", "fallback", "fallback-denied",
                 "escalation", "mandatory-quality-hold", "replay-after-lost-send", "durable-worker",
                 "timeout", "unknown-usage", "overrun", "sse-disconnect")


async def gateway(root: Path, *, configure_budget: Callable[[Budgets], None] | None = None,
                  learning_observer: Callable | None = None) -> dict:
    from openai.types.completion_usage import CompletionUsage, PromptTokensDetails

    pricing = _fixtures_for(ALIASES)
    results = []
    for mode in ("off", "guarded"):
        async with isolated_gateway(pricing, 1, root) as (app, ledger):
            if learning_observer is not None:
                from llm_cost_router.learning.feedback import LearningStore, Scope

                app.state.learning = LearningStore(ledger.sessions, Scope(deployment=f"b20-{mode}"), origin="synthetic")
            app.state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), MODEL)))
            app.state.candidate_credentials = {"openai": True, "anthropic": True}
            app.state.offline_openai_client = app.state.providers["openai"]._client
            key = SecretStr(Fernet.generate_key().decode())
            app.state.request_idempotency = RequestIdempotency(ledger, key, "isolated", "synthetic-gateway", 60)
            cfg = settings.get_settings().model_copy(update={"background_payload_key": key})
            for name in GATEWAY_CASES:
                app.state.reliability = runtime = Reliability(ReliabilityPolicy(id="synthetic-b18",
                    retry=RetryPolicy(max_attempts=2, base_seconds=.001, jitter="none", allow_ambiguous_dispatch=True),
                ), origin="synthetic_fixture")
                app.state.fallback_policy = None
                app.state.durable_verification = None
                app.state.recovery_policy = None
                app.state.verification_mode = "off"
                app.state.verification_policy = None
                app.state.verification_origin = "synthetic_fixture"
                repo, budget_id, period = setup(ledger, f"case-{name}", "0" if name == "denied" else "10")
                if configure_budget is not None and mode == "guarded":
                    configure_budget(repo)
                ledger.budgets = repo if mode == "guarded" else None
                wire = Case(id=name, task="question_answering", request=CompletionRequest(
                    prompt="Give a synthetic short description.", max_tokens=16, stream=name == "sse-disconnect",
                    system_instruction=None if name == "durable-worker" else "Use text.",
                ), answer="A synthetic answer.")
                fallback = name.startswith("fallback")
                if fallback:
                    app.state.fallback_policy = FallbackPolicy(
                        id="synthetic-fallback", candidates=(ALT,), allow_unknown_context=True,
                        allow_ambiguous_dispatch=True, allowed=("unavailable",), transitions=(("openai", "anthropic"),),
                    )
                fault = {
                    "retry": ("rate", "success"), "retry-denied": ("rate", "success"), "timeout": ("timeout",),
                    "unknown-usage": ("unknown",), "sse-disconnect": ("stream-partial",),
                }.get(name, ("server", "server") if fallback else ("success",))
                _provider(app, Fault(name, fault))
                if name in ("escalation", "mandatory-quality-hold"):
                    sample = _cases(root)[0]
                    wire = Case(id=sample.case.id, task=sample.case.category, request=sample.case.request, answer=sample.original)
                    app.state.verification_mode = "selective"
                    app.state.verification_policy = VerificationPolicy(
                        id="synthetic-threshold", population="fixture", default_scope="required", local_cases=(_binding(sample),),
                    )
                    app.state.recovery_policy = RecoveryPolicy(
                        id="synthetic-replacement", candidates=("gpt-4o",), required=True, failure="withhold", stream="reject",
                    )
                    app.state.offline_openai_client.chat.completions.create = recovery_sdk((sample,))
                published: list[str] = []
                jobs = None
                if name == "durable-worker":
                    app.state.verification_mode = "selective"
                    fixture = Fixture(wire, True, 4)
                    selected = _policies((fixture,))["all-applicable"]
                    app.state.verification_policy = selected
                    app.state.offline_openai_client.chat.completions.create = _sdk_for((fixture,))
                    jobs = Jobs(ledger, guarded=True)
                    app.state.durable_verification = Scheduling(Publisher(jobs, published.append), PayloadCipher(key), 90, 5)

                underlying = app.state.offline_openai_client.chat.completions.create

                async def call(**kwargs):
                    ordinal = invocation.get().calls
                    if mode == "guarded" and ((name in ("retry-denied", "mandatory-quality-hold", "overrun") and ordinal == 0)
                                              or name == "fallback-denied" and ordinal == 1):
                        repo.revise(period, capacity=repo.inspect(period)[0].held, revision=1)
                    reply = await underlying(**kwargs)
                    if name == "overrun":
                        reply = reply.model_copy(update={"usage": CompletionUsage(
                            prompt_tokens=120000, completion_tokens=4, total_tokens=120004,
                            prompt_tokens_details=PromptTokensDetails(cached_tokens=0),
                        )})
                    return reply

                app.state.offline_openai_client.chat.completions.create = call
                probe = Probe(wire)
                token = invocation.set(probe)
                clock = perf_counter()
                job_state = None
                replay_calls = None
                replay_status = None
                with ledger.sessions() as session:
                    before = set(session.scalars(select(AccountingRequest.id)))
                try:
                    keyed = name == "replay-after-lost-send"
                    response = await _exchange(app, wire, keyed=keyed, lost=keyed, disconnect=name == "sse-disconnect")
                    if keyed:
                        invocations_before = probe.calls
                        replay_status, _, replay = await _exchange(app, wire, keyed=True)
                        replay_calls = probe.calls - invocations_before
                        assert replay and replay_calls == 0
                    if jobs is not None:
                        env = JudgeEnvironment(MODEL_REGISTRY, app.state.providers, app.state.candidate_credentials,
                                               app.state.pricing_config, app.state.pricing_registry)

                        @asynccontextmanager
                        async def worker(_):
                            yield SelectiveVerification("selective", selected, env, origin="synthetic_fixture"), runtime

                        assert len(published) == 1
                        job_id = UUID(published[0])
                        assert len(repo.inspect(period)[1]) == (1 if mode == "guarded" else 0)
                        deliveries = await asyncio.gather(*(execute(job_id, jobs, cfg, runtime=worker) for _ in range(2)))
                        assert "not_claimed" in deliveries
                        job_state = jobs.status(job_id)
                finally:
                    invocation.reset(token)
                elapsed = (perf_counter() - clock) * 1000
                with ledger.sessions() as session:
                    parents = set(session.scalars(select(AccountingRequest.id))) - before
                assert len(parents) == 1
                parent = parents.pop()
                receipt = aggregate_request(ledger, parent)
                _, attempts = ledger.snapshot(parent)
                assert receipt.counts.potentially_dispatched == probe.calls
                balances = balance_data(repo, period)
                assert balances["reconstructed"]
                assert len(balances["reservations"]) == (probe.calls if mode == "guarded" else 0)
                if mode == "guarded" and receipt.known_subtotal is not None:
                    assert balances["spent"] == receipt.known_subtotal
                status, delivered, _ = response
                if learning_observer is not None:
                    learning_observer(app.state.learning, mode, name, parent, probe.calls)
                extra = {}
                if configure_budget is not None:
                    from llm_cost_router.budget.allocation import Allocations, inspect_unattributed

                    allocations = Allocations(repo)
                    charges = allocations.period(period) if mode == "guarded" else inspect_unattributed(ledger.sessions, parent)
                    assert mode == "off" or allocations.verify(period)
                    events, pending = repo.warnings(period) if mode == "guarded" else ((), 0)
                    extra = {"allocation": charges.model_dump(mode="json"),
                             "allocation_conserved": mode == "guarded",
                             "warning_ids": [event.id for event in events], "pending_warnings": pending}
                results.append({
                    "mode": mode, "case": name, "http": status, "answer_delivered": delivered or replay_status == 200,
                    "replay_calls": replay_calls, "sdk_invocations": probe.calls, "known_usd": receipt.known_subtotal,
                    "complete_usd": receipt.total, "accounting_id": parent, "period": period, "budget": budget_id,
                    "attempts": [{"id": x.id, "purpose": x.purpose, "status": x.status} for x in attempts],
                    "job_state": job_state["state"] if job_state else None,
                    "verification": receipt.verification, "balance": balances, "ms": elapsed,
                    **extra,
                })
    metrics = {}
    for arm in ("off", "guarded"):
        rows = [r for r in results if r["mode"] == arm]
        metrics[arm] = {
            "scenarios": len(rows), "sdk_invocations": sum(r["sdk_invocations"] for r in rows),
            "purposes": dict(Counter(a["purpose"] for r in rows for a in r["attempts"])),
            "answers": sum(r["answer_delivered"] for r in rows),
            "known_usd": sum_known_amounts(r["known_usd"] for r in rows),
            "complete_request_costs": sum(r["complete_usd"] is not None for r in rows),
            "completed_verification": sum(r["verification"] == "completed" for r in rows),
            "local_ms": _latencies([r["ms"] for r in rows]),
        }
    return export("gateway", {"cases": GATEWAY_CASES, "pricing": pricing.model_dump(mode="json"), "modes": ["off", "guarded"]},
                  results, metrics)


async def _exchange(app, wire: Case, *, keyed=False, lost=False, disconnect=False) -> tuple[int, bool, bool]:
    state = _scope()
    if keyed:
        state["headers"].append((b"idempotency-key", b"synthetic-lost-send"))
    first = True
    delta = asyncio.Event()
    status = 0
    replay = False
    body = bytearray()

    async def receive():
        nonlocal first
        if first:
            first = False
            return {"type": "http.request", "body": wire.request.model_dump_json().encode(), "more_body": False}
        await delta.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status, replay
        if message["type"] == "http.response.start":
            status = message["status"]
            replay = dict(message["headers"]).get(b"idempotency-replayed") == b"true"
        elif message["type"] == "http.response.body":
            if lost:
                raise OSError("Synthetic loss of finalized response body")
            packet = message.get("body", b"")
            body.extend(packet)
            if disconnect and b"event: delta" in packet:
                delta.set()

    try:
        async with asyncio.timeout(8):
            await app(state, receive, send)
    except (OSError, RuntimeError):
        if not lost:
            raise
    return status, status == 200 and (b"event: final" in body if wire.request.stream else bool(body)), replay
