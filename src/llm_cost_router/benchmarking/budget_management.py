"""B19 financial policy experiments using disposable databases and synthetic SDKs."""

import asyncio
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from threading import Barrier
from time import perf_counter
from unittest.mock import patch

import httpx
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.benchmarking import budgets as b18
from llm_cost_router.benchmarking.fixtures import Probe, invocation
from llm_cost_router.benchmarking.intelligent import benchmark_policy, synthetic_history
from llm_cost_router.benchmarking.metrics import Case, _latencies
from llm_cost_router.benchmarking.recovery import _binding, _cases, _sdk as recovery_sdk
from llm_cost_router.benchmarking.reliability import Fault, _provider
from llm_cost_router.benchmarking.runner import _fixtures_for, _response, isolated_gateway
from llm_cost_router.budget import routing, warnings
from llm_cost_router.budget.allocation import Allocations
from llm_cost_router.budget.policy import BudgetPolicy, HardPolicy, WarningPolicy
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.cost.budget import Budgets
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError, ReservationProposal
from llm_cost_router.cost.calculation import calculate_actual_cost
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.cost.money import sum_known_amounts
from llm_cost_router.cost.pricing import PricingRates, PricingRegistry
from llm_cost_router.cost.reconciliation import apply_correction, evidence_input
from llm_cost_router.database.budget_policy_models import BudgetRoutingRecord
from llm_cost_router.database.routing_decisions import load_decision
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.policy import Weights
from llm_cost_router.router.prediction_evidence import EvidenceBook
from llm_cost_router.router.router import Router
from llm_cost_router.reliability.fallback import FallbackPolicy
from llm_cost_router.reliability.policy import CircuitPolicy, ReliabilityPolicy, RetryPolicy
from llm_cost_router.reliability.runtime import Reliability
from llm_cost_router.verification.policy import VerificationPolicy
from llm_cost_router.verification.recovery_policy import RecoveryPolicy

DATE = b18.DATE
PREFERRED = "gpt-4o"
CHEAP = "gpt-4o-mini"
WARNING = WarningPolicy(id="b19-thresholds", spent_bps=(5000, 7500, 9000, 10000), commitment_bps=(5000, 7500, 9000, 10000))


def attach(repo: Budgets, *, aware=False, unknown="protect_hold", strict=False) -> None:
    repo.policy = BudgetPolicy(scope=repo.scope, hard=HardPolicy(
        id="b19-enforcement", guarantee="proven_api_charge_bound" if strict else "reservation",
        unknown_exposure=unknown, attest_local_no_cloud=strict,
    ), warnings=WARNING, financial_routing=aware)
    repo.local_loopback = strict


def _denial(action, *args) -> str:
    try:
        action(*args)
    except BudgetAdmissionError as error:
        return error.reason
    raise AssertionError("Expected financial denial")


async def enforcement(root: Path) -> dict:
    fixture = await b18.gateway(root, configure_budget=attach)
    race = await b18.reservations(root)
    controls = []
    async with isolated_gateway(_fixtures_for({CHEAP}), 1, root) as (_, storage):
        for name in ("strict", "uncertain", "overrun"):
            budgets, _, period = b18.setup(storage, f"enforcement-{name}", "0" if name == "strict" else "10")
            attach(budgets, strict=name == "strict", unknown="block_chargeable" if name == "uncertain" else "protect_hold")
            ledger = ProviderCallLedger(storage.sessions, budgets=budgets)
            if name == "strict":
                reason = _denial(b18.acquired, ledger, "0")
                local = ReservationProposal(method="local_api_zero", amount=Decimal(0), expected=Decimal(0),
                                            input_tokens=3, output_cap=8, price_id=None, provider="ollama", model="llama3.2")
                root_request = ledger.create_request("offline-zero", "trace")
                attempt = ledger.prepare_attempt(root_request, purpose="original", provider="ollama",
                                                 requested_model="llama3.2", reservation=local)
                ledger.mark_dispatched(attempt)
                ledger.finalize(attempt, b18.charge("0"))
            else:
                _, attempt = b18.acquired(ledger, "4")
                ledger.mark_dispatched(attempt)
                evidence = AttemptEvidence(status="timeout") if name == "uncertain" else b18.charge("12")
                ledger.finalize(attempt, evidence)
                reason = _denial(b18.acquired, ledger, "1")
            controls.append({"scenario": name, "denial": reason, "attempt": attempt, "balance": b18.balance_data(budgets, period),
                             "hard_fingerprint": budgets.hard_fingerprint, "scripted_ledger_markers": 1, "sdk_invocations": 0})
    harness = {"gateway": fixture["cases"], "repository_controls": controls, "competing": race["cases"]}
    metrics = {"gateway": fixture["metrics"], "competing": race["metrics"],
               "repository_denials": dict(Counter(row["denial"] for row in controls))}
    return b18.export("enforcement", {"gateway": fixture["manifest"], "competing": race["manifest"],
                                    "controls": ["strict", "uncertain", "overrun"]}, harness, metrics)


async def warning_experiment(root: Path) -> dict:
    times: dict[str, list[float | None]] = defaultdict(list)
    async with isolated_gateway(_fixtures_for({CHEAP}), 1, root) as (_, storage):
        repo, _, period = b18.setup(storage, "warning-experiment", "100")
        attach(repo)
        ledger = ProviderCallLedger(storage.sessions, budgets=repo)
        gate = Barrier(2)

        def prepare(_index):
            gate.wait(timeout=10)
            return b18.timed(times["competing_reservation_and_warning"], b18.acquired, ledger, "40")[1]

        with ThreadPoolExecutor(2) as pool:
            a, b = list(pool.map(prepare, range(2)))
        ledger.mark_dispatched(a)

        def unavailable(*_):
            raise OperationalError(None, None, RuntimeError("Synthetic event sink failure"))

        with patch.object(warnings, "_flush_events", unavailable):
            assert b18.timed(times["settlement_while_event_write_fails"], ledger.finalize, a, b18.charge("60"))
            pending = repo.warnings(period)[1]
            assert pending == 3
            ledger.finalize(b, AttemptEvidence(status="not_dispatched"))
        before = repo.warnings(period)[0]
        rows, repaired_pending = b18.timed(times["warning_repair"], repo.warnings, period, repair=True)
        assert repaired_pending == 0 and len(rows) == len(before) + pending
        b18.timed(times["duplicate_settlement_and_warning"], ledger.finalize, a, b18.charge("60"))
        assert [r.id for r in repo.warnings(period)[0]] == [r.id for r in rows]
        _, uncertain = b18.acquired(ledger, "10")
        ledger.mark_dispatched(uncertain)
        ledger.finalize(uncertain, AttemptEvidence(status="timeout"))
        repo.revise(period, capacity=Decimal("50"), revision=1, close=True)
        newer = repo.add_period(DATE + timedelta(days=1), DATE + timedelta(days=2), Decimal("0"))
        final, unprojected = repo.warnings(period)
        assert not unprojected and not repo.warnings(newer)[0]
    cases = [{"event": r.id, "period": r.period_id, "metric": r.metric, "bps": r.threshold_bps,
              "cause": r.cause, "observation": r.observation, "severity": r.severity, "fingerprint": r.fingerprint} for r in final]
    return b18.export("warnings", {"capacity": "100", "contenders": ["40", "40"], "actual": "60",
                                 "reduced_capacity": "50", "new_capacity": "0", "policy": WARNING.model_dump(mode="json")},
                      cases, {"durable_events": len(cases), "pending_repaired": pending, "externally_delivered": 0,
                              "sdk_invocations": 0, "by_metric": dict(Counter(row["metric"] for row in cases)),
                              "local_ms": {k: _latencies(v) for k, v in times.items()}})


ROUTING_CASES = (
    "preferred-affordable", "cheaper-feasible", "mandatory-quality", "no-affordable-model", "missing-price",
    "unknown-quality", "same-provider-only", "stale-snapshot", "stream", "explicit-model", "concurrent-reservations",
    "capability", "circuit", "overrun", "unresolved", "retry", "fallback", "quality-recovery", "mandatory-quality-withheld",
)


def pricing_fixture():
    base = _fixtures_for(set(MODEL_REGISTRY))
    records = tuple(record.model_copy(update={"rates": PricingRates(
        standard_input=Decimal(2), standard_output=Decimal(100 if record.native_model == PREFERRED else 2),
    )}) if record.native_model in (CHEAP, PREFERRED) else record for record in base.records)
    return base.model_copy(update={"records": records})


async def routing_experiment(root: Path, *, learning_observer=None) -> dict:
    from openai.types.completion_usage import CompletionUsage, PromptTokensDetails

    pricing = pricing_fixture()
    history = EvidenceBook(synthetic_history(pricing, datetime.now(UTC)))
    populations = []
    timings: dict[str, list[float | None]] = defaultdict(list)
    for arm in ("existing", "guarded", "budget-aware"):
        async with isolated_gateway(pricing, 2, root) as (app, ledger):
            state = app.state
            if learning_observer is not None:
                from llm_cost_router.learning.feedback import LearningStore, Scope

                state.learning = LearningStore(ledger.sessions, Scope(deployment=f"b20-{arm}"), origin="synthetic")
            state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), CHEAP)))
            state.routing_mode = "intelligent"
            state.experimental_routing_evidence = True
            state.candidate_credentials = dict.fromkeys(state.providers, True)
            state.verification_mode = "off"
            state.offline_openai_client = state.providers["openai"]._client
            for case in ROUTING_CASES:
                state.reliability = None
                state.fallback_policy = None
                state.recovery_policy = None
                state.verification_mode = "off"
                state.verification_policy = None
                state.verification_origin = "synthetic_fixture"
                recovery = case in ("quality-recovery", "mandatory-quality-withheld")
                allowed = {
                    "same-provider-only": (CHEAP, PREFERRED, "claude-haiku-4-5"),
                    "capability": (CHEAP, PREFERRED, "gemini-3-flash"),
                }.get(case, (CHEAP,) if recovery else (CHEAP, PREFERRED))
                state.routing_policy = benchmark_policy("quality-first").model_copy(update={
                    "allow": allowed, "min_quality": Decimal(".8" if case == "mandatory-quality" else ".6"),
                    "weights": Weights(quality=Decimal(100), latency=Decimal(1)),
                })
                state.candidate_history = EvidenceBook() if case == "unknown-quality" else history
                state.pricing_registry = pricing.build_registry(PricingRegistry(records=()))
                if case == "missing-price":
                    state.pricing_registry = PricingRegistry(records=tuple(
                        r for r in state.pricing_registry.records if r.native_model != PREFERRED
                    ))
                limit = {"preferred-affordable": "1", "circuit": "1", "no-affordable-model": "0", "fallback": ".003",
                         "concurrent-reservations": ".0004", "quality-recovery": "10"}.get(case, ".002")
                repo, _, period = b18.setup(ledger, case, limit)
                attach(repo, aware=arm == "budget-aware", unknown="block_chargeable" if case == "unresolved" else "protect_hold")
                ledger.budgets = repo if arm != "existing" else None
                wire = Case(id=case, task="question_answering", request=CompletionRequest(
                    prompt="Answer the fixed synthetic task.", system_instruction="Use text.", max_tokens=20,
                    stream=case in ("stream", "capability"),
                ), answer="Synthetic fixed answer.")
                fault = {"retry": ("rate", "success"), "fallback": ("server", "server")}.get(case, ("success",))
                _provider(app, Fault(case, fault))
                if case in ("circuit", "retry", "fallback"):
                    state.reliability = Reliability(ReliabilityPolicy(
                        id="b19-fixture-reliability",
                        retry=RetryPolicy(max_attempts=2, base_seconds=.001, jitter="none", allow_ambiguous_dispatch=True),
                        circuit=CircuitPolicy(enabled=case == "circuit", failure_threshold=1),
                    ), origin="synthetic_fixture")
                    if case == "circuit":
                        breaker = state.reliability.circuit
                        breaker.record(breaker.acquire(("openai", PREFERRED)), "failure")
                    if case == "fallback":
                        state.fallback_policy = FallbackPolicy(
                            id="b19-fixture-fallback", candidates=("claude-sonnet-5",), allow_unknown_context=True,
                            allow_ambiguous_dispatch=True, allowed=("unavailable",), transitions=(("openai", "anthropic"),),
                        )
                simulated_exposure = None
                if case == "unresolved" and arm != "existing":
                    historical = ProviderCallLedger(ledger.sessions, budgets=repo)
                    _, simulated_exposure = b18.acquired(historical, ".0001")
                    historical.mark_dispatched(simulated_exposure)
                    historical.finalize(simulated_exposure, AttemptEvidence(status="timeout"))
                if case == "overrun":
                    original_sdk = state.offline_openai_client.chat.completions.create

                    async def record_large_usage(**kwargs):
                        result = await original_sdk(**kwargs)
                        return result.model_copy(update={"usage": CompletionUsage(
                            prompt_tokens=120000, completion_tokens=4, total_tokens=120004,
                            prompt_tokens_details=PromptTokensDetails(cached_tokens=0),
                        )})

                    state.offline_openai_client.chat.completions.create = record_large_usage
                expected_answer = wire.answer
                if recovery:
                    sample = _cases(root)[0]
                    request = sample.case.request.model_copy(update={"max_tokens": 20})
                    sample = replace(sample, case=sample.case.model_copy(update={"request": request}))
                    wire = Case(id=sample.case.id, task=sample.case.category, request=sample.case.request, answer=sample.original)
                    expected_answer = sample.alternative
                    state.verification_mode = "selective"
                    state.verification_policy = VerificationPolicy(
                        id="b19-local-gate", population="synthetic", default_scope="required", local_cases=(_binding(sample),),
                    )
                    state.recovery_policy = RecoveryPolicy(
                        id="b19-fixture-recovery", candidates=(PREFERRED,), required=True, failure="withhold", stream="reject",
                    )
                    state.offline_openai_client.chat.completions.create = recovery_sdk((sample,))

                async def invoke(client):
                    probe = Probe(wire)
                    token = invocation.set(probe)
                    start = perf_counter()
                    try:
                        body = wire.request.model_dump(mode="json")
                        if case == "explicit-model":
                            body["model"] = PREFERRED
                        response = await client.post("/v1/completions", json=body)
                    finally:
                        invocation.reset(token)
                    packet, answer = _response(response.content, wire.request.stream) if response.status_code == 200 else ({}, None)
                    accounting = aggregate_request(ledger, probe.accounting_id) if probe.accounting_id else None
                    decision = load_decision(ledger.sessions, probe.accounting_id) if probe.accounting_id else None
                    recorded = ledger.snapshot(probe.accounting_id) if probe.accounting_id else None
                    return {
                        "http": response.status_code, "error": response.json().get("error_code") if response.status_code != 200 else None,
                        "delivered": answer is not None, "correct_fixture": answer == expected_answer, "sdk_invocations": probe.calls,
                        "known_usd": accounting.known_subtotal if accounting else None, "complete_usd": accounting.total if accounting else None,
                        "attempt": decision.attempt_id if decision else None,
                        "selected": decision.execution_target.alias if decision else None,
                        "delivered_model": packet.get("model") if answer is not None else None,
                        "executed": [{"attempt": call.id, "provider": call.provider, "native_model": call.requested_model,
                                      "purpose": call.purpose} for call in recorded[1]] if recorded else [],
                        "verification": accounting.verification if accounting else None,
                        "ms": (perf_counter() - start) * 1000,
                    }

                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
                    if case == "stale-snapshot" and arm == "budget-aware":
                        persist = routing.persist_plan

                        def stale(*args):
                            persist(*args)
                            repo.revise(period, capacity=Decimal(0), revision=1)

                        with patch.object(routing, "persist_plan", stale):
                            results = [await invoke(client)]
                    elif case == "concurrent-reservations" and arm == "budget-aware":
                        gate = Barrier(2)
                        release = asyncio.Event()
                        persist = routing.persist_plan
                        provider = state.offline_openai_client.chat.completions.create

                        def simultaneous(*args):
                            persist(*args)
                            gate.wait(timeout=8)

                        async def held_until_competitor_finishes(**kwargs):
                            await release.wait()
                            return await provider(**kwargs)

                        state.offline_openai_client.chat.completions.create = held_until_competitor_finishes
                        with patch.object(routing, "persist_plan", simultaneous):
                            tasks = [asyncio.create_task(invoke(client)) for _ in range(2)]
                            try:
                                await asyncio.wait(tasks, timeout=5, return_when=asyncio.FIRST_COMPLETED)
                            finally:
                                release.set()
                            results = await asyncio.gather(*tasks)
                        assert sorted(r["http"] for r in results) == [200, 409]
                    elif case == "concurrent-reservations":
                        results = await asyncio.gather(invoke(client), invoke(client))
                    else:
                        results = [await invoke(client)]
                with ledger.sessions() as sql:
                    audits = sql.scalars(select(BudgetRoutingRecord).where(BudgetRoutingRecord.period_id == period)).all()
                if learning_observer is not None:
                    learning_observer(state.learning, arm, case)
                if arm == "budget-aware" and case == "preferred-affordable":
                    assert repo.policy is not None and audits
                    terms = repo.policy.model_dump_json()
                    candidate = next(row["proposal"] for row in audits[0].payload["candidates"] if row["proposal"])
                    proposal = ReservationProposal.model_validate(candidate)
                    for _ in range(20):
                        b18.timed(timings["policy_validation"], BudgetPolicy.model_validate_json, terms)
                        observed = b18.timed(timings["snapshot"], routing.snapshot, repo)
                        b18.timed(timings["candidate_classification"], routing.classify, repo, observed, proposal)
                populations.append({"arm": arm, "case": case, "results": results,
                                    "simulated_exposure": simulated_exposure,
                                    "advisories": [{"id": a.id, "result": a.result, "reason": a.reason, "payload": a.payload} for a in audits],
                                    "balance": b18.balance_data(repo, period) if arm != "existing" else None})
    metrics = {}
    for arm in ("existing", "guarded", "budget-aware"):
        cases = [case for case in populations if case["arm"] == arm]
        calls = [r for case in cases for r in case["results"]]
        audits = [a for case in cases for a in case["advisories"]]
        metrics[arm] = {
            "requests": len(calls), "sdk_invocations": sum(r["sdk_invocations"] for r in calls),
            "delivered": sum(r["delivered"] for r in calls), "correct_fixture_deliveries": sum(r["correct_fixture"] for r in calls),
            "known_usd": sum_known_amounts(r["known_usd"] for r in calls),
            "complete_costs": sum(r["complete_usd"] is not None for r in calls),
            "selected": dict(Counter(r["selected"] for r in calls if r["selected"])),
            "financially_denied": sum(bool(r["error"] and r["error"].startswith("BUDGET_")) for r in calls),
            "candidate_financial_reasons": dict(Counter(row["reason"] for a in audits for row in a["payload"]["candidates"])),
            "local_ms": _latencies([r["ms"] for r in calls]),
        }
    return b18.export("routing", {"cases": ROUTING_CASES,
                                 "answers": "Fixed task/model fixture and correctness labels reused across policy arms.",
                                 "pricing": pricing.model_dump(mode="json")}, populations,
                      {**metrics, "component_ms": {k: _latencies(v) for k, v in timings.items()}})


async def allocation_experiment(root: Path) -> dict:
    sample = await b18.gateway(root, configure_budget=attach)
    rows = [r for r in sample["cases"] if r["mode"] == "guarded"]
    allocations = [a for r in rows for a in r["allocation"]["attempts"]]
    total = sum_known_amounts(Decimal(a["known_usd"]) if a["known_usd"] is not None else None for a in allocations)
    breakdown = {}
    for axis in ("by_provider", "by_reported_model", "by_purpose"):
        counts: dict[str, list[Decimal]] = defaultdict(list)
        for row in rows:
            for label, amount in row["allocation"][axis].items():
                counts[label].append(Decimal(amount))
        breakdown[axis] = {key: sum_known_amounts(values) for key, values in counts.items()}
        assert sum_known_amounts(breakdown[axis].values()) == total
    times: dict[str, list[float | None]] = defaultdict(list)
    async with isolated_gateway(_fixtures_for({CHEAP}), 1, root) as (app, storage):
        tick = [DATE]
        repo, _, initial = b18.setup(storage, "allocation-correction", clock=lambda: tick[0])
        attach(repo)
        later = DATE + timedelta(days=1)
        newer = repo.add_period(later, later + timedelta(days=1), Decimal(10))
        ledger = ProviderCallLedger(storage.sessions, budgets=repo)
        parent, attempt = b18.acquired(ledger, "4")
        ledger.mark_dispatched(attempt, DATE)
        cfg = app.state.pricing_config.context_for("openai", CHEAP)
        result = calculate_actual_cost("openai", CHEAP, CHEAP, None, registry=app.state.pricing_registry,
                                       context=cfg, started_at=DATE)
        original = AttemptEvidence.capture("completed", result, None, received_response=True,
                                           outcome="completed", provider_response_id="synthetic-b19")
        ledger.finalize(attempt, original)
        ledger.close_foreground(parent, None, expects_verification=True)
        ledger.transition_verification(parent, "running")
        tick[0] = later
        step = ledger.prepare_attempt(parent, purpose="judge", provider="openai", requested_model=CHEAP,
                                      predecessor=attempt, reservation=b18.synthetic_proposal("2"))
        ledger.mark_dispatched(step, later)
        ledger.finalize(step, AttemptEvidence(status="completed", currency="USD",
                                             charge_status="partial", subtotal=Decimal(".000100")))
        update = evidence_input.validate_python({
            "kind": "external_usage", "source": "offline-fixture", "evidence_id": "b19-approved", "observed_at": later,
            "accounting_id": parent, "provider": "openai", "native_model": CHEAP, "receipt": "synthetic-b19",
            "dispatched_at": DATE, "input_tokens": 100, "output_tokens": 20, "cached_read": 0,
        })
        correction = apply_correction(ledger, update, approved_by="offline-operator")
        audit = Allocations(repo)
        old, new = [b18.timed(times["allocation_query"], audit.period, p) for p in (initial, newer)]
        assert all(b18.timed(times["allocation_integrity"], audit.verify, p) for p in (initial, newer))
        assert old.attempts[0].correction == correction and old.complete_usd is not None and new.complete_usd is None
    unattributed = [r["allocation"] for r in sample["cases"] if r["mode"] == "off"]
    cases = {"gateway": rows, "correction": old.model_dump(mode="json"), "later_partial": new.model_dump(mode="json"),
             "unattributed": unattributed}
    return b18.export("allocation", {"gateway": sample["manifest"], "correction": "receipt-linked usage in original period",
                                    "later": "partial judge charge in next period"}, cases,
                      {"guarded_actual_mock_attempts": len(allocations), "guarded_known_usd": total,
                       "guarded_incomplete_attempts": sum(a["unresolved"] for a in allocations), "breakdowns": breakdown,
                       "synthetic_corrected_usd": old.complete_usd, "synthetic_later_subtotal_usd": new.known_usd,
                       "unattributed_attempts": sum(row["unattributed_attempts"] for row in unattributed),
                       "local_ms": {k: _latencies(v) for k, v in times.items()}})
