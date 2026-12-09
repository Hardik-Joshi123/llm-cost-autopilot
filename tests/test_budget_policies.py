from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from decimal import Decimal
from threading import Barrier

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import OperationalError

from llm_cost_router.budget import warnings
from llm_cost_router.budget.allocation import Allocations, inspect_unattributed
from llm_cost_router.budget.policy import BudgetPolicy, HardPolicy, WarningPolicy, loopback_ollama
from llm_cost_router.cost.budget import Budgets
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError, ReservationProposal
from llm_cost_router.cost.calculation import calculate_actual_cost
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.cost.reconciliation import apply_correction
from test_budget_model import AT, END, guarded, proposal, reserve
from test_cost_reconciliation import AT as PRICE_AT, SYNTHETIC_PRICE, usage_input
from test_ledger_migrations import migrate
from test_pricing_activation import CONTEXT
from test_provider_call_ledger import evidence, make_original


def bind(repo, *, guarantee="reservation", unknown="protect_hold", financial=False, warn=False, local=False):
    repo.policy = BudgetPolicy(
        scope=repo.scope, hard=HardPolicy(id="hard", guarantee=guarantee, unknown_exposure=unknown,
                                        attest_local_no_cloud=local), financial_routing=financial,
        warnings=WarningPolicy(id="warning", spent_bps=(5000, 7500, 10000), commitment_bps=(5000, 7500, 10000))
        if warn else None,
    )
    repo.local_loopback = local


def test_policy_validation_and_local_trust():
    with pytest.raises(ValueError):
        BudgetPolicy.model_validate({"scope": "external://caller", "hard": {"id": "test"}})
    with pytest.raises(ValueError):
        HardPolicy(id="test", guarantee="optimistic")
    for bps in ((1, 1), (5000, 4500), (0,), (10001,), (1.0,)):
        with pytest.raises(ValueError):
            WarningPolicy(id="bad", spent_bps=bps)
    assert loopback_ollama("http://127.0.0.1:11434")
    assert loopback_ollama("http://[::1]:11434")
    assert not loopback_ollama("http://localhost:11434")
    assert not loopback_ollama("http://internal.example:11434")
    assert HardPolicy(id="test").fingerprint == HardPolicy(id="test").fingerprint


def test_estimate_does_not_count_as_proven_ceiling_and_local_zero_requires_attestation(ledger):
    ledger, repo, period = guarded(ledger, "0")
    bind(repo, guarantee="proven_api_charge_bound", local=True)
    with pytest.raises(BudgetAdmissionError) as remote:
        reserve(ledger, "0")
    assert remote.value.error_code == "BUDGET_CHARGE_BOUND_UNAVAILABLE"
    local = ReservationProposal(
        method="local_api_zero", provider="ollama", model="llama3.2", price_id=None,
        amount=Decimal(0), expected=Decimal(0), input_tokens=2, output_cap=20,
    )
    parent = ledger.create_request("local", "trace")
    repo.local_loopback = False
    with pytest.raises(BudgetAdmissionError):
        ledger.prepare_attempt(parent, purpose="original", provider=local.provider,
                               requested_model=local.model, reservation=local)
    repo.local_loopback = True
    attempt = ledger.prepare_attempt(parent, purpose="original", provider=local.provider,
                                     requested_model=local.model, reservation=local)
    ledger.mark_dispatched(attempt)
    assert ledger.finalize(attempt, evidence("0"))
    assert Allocations(repo).period(period).complete_usd == 0
    assert Allocations(repo).verify(period)


def test_unresolved_and_projection_block_at_times_of_reserve_and_dispatch(ledger):
    tick = [AT]
    ledger, repo, first = guarded(ledger, clock=lambda: tick[0])
    bind(repo, unknown="block_chargeable")
    later = repo.add_period(END, END + timedelta(days=1), Decimal(10))
    _, blocked = reserve(ledger)
    _, original = reserve(ledger)
    ledger.mark_dispatched(original)
    with pytest.raises(BudgetAdmissionError, match="Financial") as error:
        ledger.mark_dispatched(blocked)
    assert error.value.error_code == "BUDGET_EXPOSURE_UNRESOLVED"
    ledger.finalize(blocked, AttemptEvidence(status="not_dispatched"))
    ledger.finalize(original, AttemptEvidence(status="timeout"))
    tick[0] = END
    with pytest.raises(BudgetAdmissionError) as exposure:
        reserve(ledger)
    assert exposure.value.reason == "unresolved_exposure"
    assert repo.inspect(first)[0].exposed == Decimal(4) and repo.inspect(later)[1] == ()


def test_hard_policy_preserves_actual_overrun_and_revision_before_dispatch(ledger):
    ledger, repo, period = guarded(ledger)
    bind(repo, warn=True)
    _, already_dispatched = reserve(ledger)
    _, waiting = reserve(ledger)
    ledger.mark_dispatched(already_dispatched)
    ledger.finalize(already_dispatched, evidence("12"))
    with pytest.raises(BudgetAdmissionError) as denied:
        ledger.mark_dispatched(waiting)
    assert denied.value.http_status == 409
    with pytest.raises(BudgetAdmissionError):
        reserve(ledger)
    balance, _ = repo.inspect(period)
    assert (balance.spent, balance.held, balance.raw_available, balance.actual_overrun, balance.commitment_overrun) == (
        Decimal(12), Decimal(4), Decimal(-6), Decimal(2), Decimal(6),
    )
    ledger.finalize(waiting, AttemptEvidence(status="not_dispatched"))
    assert {"actual_overrun", "commitment_overrun"} <= {row.metric for row in repo.warnings(period)[0]}


def test_competing_warnings_and_exact_durable_first_crossings(ledger):
    ledger, repo, period = guarded(ledger, "100")
    bind(repo, warn=True)
    gate = Barrier(2)

    def run(_):
        gate.wait(timeout=10)
        return reserve(ledger, "40")[1]

    with ThreadPoolExecutor(2) as pool:
        a, b = list(pool.map(run, range(2)))
    rows, pending = repo.warnings(period)
    assert pending == 0
    assert {(r.metric, r.threshold_bps, r.cause) for r in rows} == {
        ("commitment", 5000, "reserved"), ("commitment", 7500, "reserved"),
    }
    ledger.mark_dispatched(a)
    ledger.finalize(a, evidence("50"))
    ledger.finalize(a, evidence("50"))
    ledger.finalize(b, AttemptEvidence(status="not_dispatched"))
    repo.revise(period, capacity=Decimal("40"), revision=1, close=True)
    after, pending = repo.warnings(period)
    assert pending == 0 and len({(r.metric, r.threshold_bps) for r in after}) == len(after)
    assert ("spent", 5000, "settled") in {(r.metric, r.threshold_bps, r.cause) for r in after}
    assert ("actual_overrun", 0, "capacity_changed") in {(r.metric, r.threshold_bps, r.cause) for r in after}
    new = repo.add_period(END, END + timedelta(days=1), Decimal(0))
    assert repo.warnings(new) == ((), 0)


def test_event_write_failure_does_not_block_execution_and_repairs_original_crossing(ledger, monkeypatch):
    ledger, repo, period = guarded(ledger)
    bind(repo, warn=True)
    original = warnings._flush_events

    def fail(*_):
        raise OperationalError(None, None, RuntimeError("private error"))

    monkeypatch.setattr(warnings, "_flush_events", fail)
    _, attempt = reserve(ledger, "8")
    ledger.mark_dispatched(attempt)
    assert ledger.finalize(attempt, evidence("1"))
    assert repo.inspect(period)[0].spent == Decimal(1) and repo.inspect(period)[0].available == Decimal(9)
    assert repo.warnings(period) == ((), 2)
    monkeypatch.setattr(warnings, "_flush_events", original)
    rows, pending = repo.warnings(period, repair=True)
    assert pending == 0 and {x.threshold_bps for x in rows} == {5000, 7500}
    assert all(x.observation["held_usd"] == "8" and x.cause == "reserved" for x in rows)


def test_effective_charge_allocation_conserves_and_keeps_prior_period(ledger):
    tick = [AT]
    guarded_ledger, repo, period = guarded(ledger, clock=lambda: tick[0])
    bind(repo, warn=True)
    newer = repo.add_period(END, END + timedelta(days=1), Decimal(10))
    request = guarded_ledger.create_request("synthetic", "trace")
    attempt = guarded_ledger.prepare_attempt(
        request, purpose="original", provider="anthropic", requested_model="sonnet",
        reservation=proposal(provider="anthropic", model="sonnet"),
    )
    guarded_ledger.mark_dispatched(attempt, PRICE_AT)
    actual = calculate_actual_cost("anthropic", "sonnet", "sonnet", None,
                                    registry=PricingRegistry(records=(SYNTHETIC_PRICE,)), context=CONTEXT, started_at=PRICE_AT)
    terminal = AttemptEvidence.capture("completed", actual, None, received_response=True, outcome="completed",
                                       provider_response_id="synthetic-receipt")
    guarded_ledger.finalize(attempt, terminal)
    tick[0] = END
    guarded_ledger.close_foreground(request, None, expects_verification=True)
    guarded_ledger.transition_verification(request, "running")
    judge = guarded_ledger.prepare_attempt(request, purpose="judge", provider="openai", requested_model="gpt-4o",
                                           predecessor=attempt, reservation=proposal())
    guarded_ledger.mark_dispatched(judge)
    guarded_ledger.finalize(judge, AttemptEvidence(status="completed", currency="USD",
                                                  charge_status="partial", subtotal=Decimal(".000001")))
    allocations = Allocations(repo)
    assert allocations.period(period).incomplete_attempts == 1
    correction = apply_correction(ledger, usage_input(request), approved_by="trusted-operator")
    old, new = allocations.period(period), allocations.period(newer)
    assert old.complete_usd == Decimal(".003") and old.attempts[0].correction == correction
    assert old.by_provider == {"anthropic": Decimal(".003")} and old.by_purpose == {"original": Decimal(".003")}
    assert new.known_usd == Decimal(".000001") and new.complete_usd is None
    assert new.by_purpose == {"judge": Decimal(".000001")}
    assert old.attempts[0].request == new.attempts[0].request
    assert allocations.verify(period) and allocations.verify(newer)
    with pytest.raises(BudgetAdmissionError):
        Allocations(Budgets(ledger.sessions, "other-scope")).period(period)
    assert guarded_ledger.snapshot(request)[1][0].evidence == terminal.model_dump(mode="json")


def test_unattributed_budget_off_attempt_and_downgrade_integrity(ledger):
    with ledger.sessions() as session:
        engine = session.get_bind()
    migrate(engine, "008_budgets", downgrade=True)
    assert "budget_warning_events" not in inspect(engine).get_table_names()
    migrate(engine, "009_budget_policies")
    request, attempt = make_original(ledger)
    ledger.mark_dispatched(attempt)
    ledger.finalize(attempt, evidence(".000001"))
    historical = inspect_unattributed(ledger.sessions, request)
    assert historical.unattributed_attempts == 1 and historical.known_usd == Decimal(".000001")
    assert historical.attempts[0].deployment is None and historical.attempts[0].period is None
    ledger, repo, period = guarded(ledger)
    bind(repo, warn=True)
    reserve(ledger, "8")
    with pytest.raises(RuntimeError, match="preserve budget policy"):
        migrate(engine, "008_budgets", downgrade=True)
    assert len(repo.warnings(period)[0]) == 2


def test_arithmetic_snapshot_accepts_012_and_atomic_phase_rejects_stale_capacity(ledger):
    from llm_cost_router.budget.routing import classify, snapshot
    from llm_cost_router.router.ranking import Selection, rank_candidates
    from test_model_ranking import policy as rank_policy, sample

    ledger, repo, period = guarded(ledger, ".050")
    bind(repo, financial=True)
    reserve(ledger, ".030")
    observed = snapshot(repo)
    assert observed.available == Decimal(".020")
    assert classify(repo, observed, proposal(".006")) == "fits_snapshot"  # Financially alone; B11 checks quality first.
    assert classify(repo, observed, proposal(".012")) == "fits_snapshot"
    assert classify(repo, observed, proposal(".035")) == "capacity_unavailable"
    profiles = sample()
    first = profiles.candidates[0].eligibility
    evaluated = {}

    def affordable(row):
        value = {"a": ".006", "b": ".012", "c": ".035"}[row.eligibility.alias]
        evaluated[row.eligibility.alias] = classify(repo, observed, proposal(value))
        return evaluated[row.eligibility.alias] == "fits_snapshot"

    decision = rank_candidates(
        profiles, rank_policy(min_quality=".80", allow=("a", "b", "c")), mode="unary",
        legacy=Selection(alias=first.alias, identity=first.identity), experimental_synthetic=True,
        financial_filter=affordable,
    )
    assert decision.selected.alias == "b" and evaluated == {"b": "fits_snapshot", "c": "capacity_unavailable"}
    assert "mandatory_threshold_failed" in next(row.reasons for row in decision.candidates if row.eligibility.alias == "a")
    reserve(ledger, ".010")
    assert snapshot(repo).available == Decimal(".010")
    parent = ledger.create_request("stale-advice", "trace")
    with pytest.raises(BudgetAdmissionError):
        reserve(ledger, ".012", request=parent)
    assert ledger.snapshot(parent)[1] == () and len(repo.inspect(period)[1]) == 2


def test_projection_failure_blocks_authorization_and_creates_repairable_warning(ledger, monkeypatch):
    from llm_cost_router.cost import budget

    ledger, repo, period = guarded(ledger)
    bind(repo, warn=True)
    _, attempt = reserve(ledger)
    ledger.mark_dispatched(attempt)
    with monkeypatch.context() as inject:
        def fail(*_):
            raise ValueError("Synthetic budget projection failure.")
        inject.setattr(budget, "_target", fail)
        assert not ledger.finalize(attempt, evidence("1"))
        with pytest.raises(BudgetAdmissionError) as unavailable:
            reserve(ledger)
        assert unavailable.value.error_code == "BUDGET_RECONCILIATION_REQUIRED"
        assert any(event.metric == "projection_blocked" for event in repo.warnings(period)[0])
    assert repo.reconcile(attempt) and Allocations(repo).verify(period)
