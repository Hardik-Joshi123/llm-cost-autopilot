from datetime import timedelta
from decimal import Decimal, localcontext

import pytest

from llm_cost_router.cost import budget
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError
from llm_cost_router.cost.calculation import calculate_actual_cost
from llm_cost_router.cost.ledger import LedgerConflict
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.cost.reconciliation import apply_correction, evidence_input, fingerprint
from llm_cost_router.database.budget_models import BudgetPeriod
from test_budget_model import AT, END, guarded, proposal, reserve
from test_cost_reconciliation import SYNTHETIC_PRICE, usage_input
from test_pricing_activation import CONTEXT
from test_provider_call_ledger import evidence


@pytest.mark.parametrize("amount", ["0", "3", "4", "7", "12", "0.000000000000000000000000123456789"])
def test_actual_is_unchanged_and_duplicate_settlement_is_a_noop(ledger, amount):
    ledger, repo, period = guarded(ledger)
    parent, call = reserve(ledger)
    reserve(ledger)
    ledger.mark_dispatched(call)
    assert ledger.finalize(call, evidence(amount))
    assert ledger.finalize(call, evidence(amount))
    with pytest.raises(LedgerConflict):
        ledger.finalize(call, evidence("6"))
    balance, records = repo.inspect(period)
    assert len(records) == 2 and balance.spent == Decimal(amount) and balance.held == 4
    with localcontext() as ctx:
        ctx.prec = 80
        assert balance.available == max(Decimal(0), Decimal(6) - Decimal(amount))
    assert balance.commitment_overrun == max(Decimal(0), Decimal(amount) - Decimal(6))
    assert balance.actual_overrun == max(Decimal(0), Decimal(amount) - Decimal(10))
    assert Decimal(ledger.snapshot(parent)[1][0].evidence["total"]) == Decimal(amount)
    assert repo.verify_balance(period)


@pytest.mark.parametrize("kind", ["missing", "partial", "possible", "separate"])
def test_expiry_or_incomplete_evidence_retains_unresolved_commitment(ledger, kind):
    ledger, repo, period = guarded(ledger)
    _, call = reserve(ledger)
    ledger.mark_dispatched(call)
    if kind == "missing":
        actual = AttemptEvidence(status="timeout", charge_status="missing_usage")
    elif kind == "partial":
        actual = AttemptEvidence(status="completed", charge_status="partial", subtotal=Decimal(3), currency="USD")
    elif kind == "separate":
        actual = evidence("3").model_copy(update={"separate_charges": ("cache_storage_unobserved",)})
    else:
        # An excluded terminal label cannot undo an already durable dispatch marker.
        actual = AttemptEvidence(status="not_dispatched")
    ledger.finalize(call, actual)
    assert repo.reconcile(call)
    balance, (row,) = repo.inspect(period)
    assert row.state == "unresolved"
    assert balance.spent == (3 if kind in ("partial", "separate") else 0)
    assert balance.held == balance.exposed == 4 - balance.spent and balance.available == 6
    assert repo.verify_balance(period)


@pytest.mark.parametrize("by_review", [False, True])
def test_definitively_unused_release_requires_fenced_no_dispatch_evidence(ledger, by_review):
    ledger, repo, period = guarded(ledger)
    parent, call = reserve(ledger)
    if by_review:
        row = ledger.snapshot(parent)[1][0]
        observation = evidence_input.validate_python({
            "kind": "confirm_not_dispatched", "source": "review", "evidence_id": "timeout-before-dispatch",
            "accounting_id": parent, "observed_at": END, "attempt_id": call, "original_sha256": fingerprint(row),
        })
        original = apply_correction(ledger, observation, approved_by="trusted-operator")
        assert apply_correction(ledger, observation, approved_by="trusted-operator") == original
    else:
        terminal = AttemptEvidence(status="not_dispatched")
        ledger.finalize(call, terminal)
        ledger.finalize(call, terminal)
    assert repo.reconcile(call)
    balance, (row,) = repo.inspect(period)
    assert row.state == "released" and row.released_at is not None
    assert balance.spent == balance.held == 0 and balance.available == 10
    with pytest.raises(LedgerConflict):
        ledger.mark_dispatched(call)
    assert repo.verify_balance(period)


def test_late_usage_correction_updates_original_period_without_rewriting_ledger(ledger):
    tick = [AT]
    ledger, repo, starting = guarded(ledger, clock=lambda: tick[0])
    later = repo.add_period(END, END + timedelta(days=1), Decimal(8))
    parent = ledger.create_request("usage", "trace")
    call = ledger.prepare_attempt(
        parent, purpose="original", provider="anthropic", requested_model="sonnet",
        reservation=proposal(provider="anthropic", model="sonnet"),
    )
    from test_cost_reconciliation import AT as CHARGED

    ledger.mark_dispatched(call, CHARGED)
    result = calculate_actual_cost("anthropic", "sonnet", "sonnet", None,
                                  registry=PricingRegistry(records=(SYNTHETIC_PRICE,)), context=CONTEXT, started_at=CHARGED)
    original = AttemptEvidence.capture("completed", result, None, received_response=True, outcome="completed",
                                       provider_response_id="synthetic-receipt")
    ledger.finalize(call, original)
    assert repo.inspect(starting)[0].exposed == 4
    repo.revise(starting, capacity=Decimal(10), revision=1, close=True)
    tick[0] = END
    reserve(ledger)
    correction = apply_correction(ledger, usage_input(parent), approved_by="operator")
    old_balance, (saved,) = repo.inspect(starting)
    assert saved.correction_id == correction and saved.state == "settled"
    assert old_balance.spent == Decimal(".003") and old_balance.held == 0
    assert repo.inspect(later)[0].spent == 0 and repo.inspect(later)[0].held == 4
    assert ledger.snapshot(parent)[1][0].evidence == original.model_dump(mode="json")
    assert repo.verify_balance(starting) and repo.verify_balance(later)


def test_projection_failure_persists_ledger_then_reconciles_without_provider(ledger, monkeypatch):
    ledger, repo, period = guarded(ledger)
    parent, call = reserve(ledger)
    ledger.mark_dispatched(call)
    with monkeypatch.context() as patch:
        def rejected(*_):
            raise ValueError("simulation of projection failure after observing usage")
        patch.setattr(budget, "_target", rejected)
        assert not ledger.finalize(call, evidence("7"))
        with pytest.raises(BudgetAdmissionError):
            reserve(ledger)
    balance, (row,) = repo.inspect(period)
    assert balance.held == 4 and row.needs_refresh and balance.blocked
    assert ledger.snapshot(parent)[1][0].evidence["total"] == "7"
    assert not repo.verify_balance(period)
    assert repo.reconcile(call) and repo.reconcile(call)
    balance, _ = repo.inspect(period)
    assert balance.spent == 7 and balance.held == 0 and balance.available == 3
    assert repo.verify_balance(period)
    with ledger.sessions.begin() as db:
        db.get(BudgetPeriod, period).spent = Decimal(8)
    assert not repo.verify_balance(period)
