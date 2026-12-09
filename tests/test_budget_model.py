from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from llm_cost_router.cost.budget import Budgets
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError, ReservationProposal
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.database.budget_models import Reservation
from test_ledger_migrations import migrate

AT = datetime(2026, 12, 4, tzinfo=UTC)
END = AT + timedelta(days=1)


def guarded(ledger, capacity="10", *, clock=lambda: AT, scope="offline-budget"):
    repo = Budgets(ledger.sessions, scope, clock=clock)
    repo.create(policy="synthetic-v1")
    period = repo.add_period(AT, END, Decimal(capacity))
    return ProviderCallLedger(ledger.sessions, budgets=repo), repo, period


def proposal(value="4", *, provider="openai", model="gpt-4o"):
    return ReservationProposal(
        method="buffered_text_v1", price_id="synthetic", provider=provider, model=model, amount=Decimal(value),
        expected=Decimal(value), input_tokens=10, output_cap=20,
    )


def reserve(ledger, value="4", *, request=None):
    request = request or ledger.create_request("correlation", "trace")
    return request, ledger.prepare_attempt(
        request, purpose="original", provider="openai", requested_model="gpt-4o", reservation=proposal(value),
    )


@pytest.mark.parametrize("amount", [Decimal("-1"), Decimal("NaN"), Decimal("Infinity"), Decimal("1e25"), 0.1])
def test_budget_rejects_invalid_capacity(ledger, amount):
    repo = Budgets(ledger.sessions, "trusted")
    repo.create(policy="p")
    with pytest.raises(ValueError):
        repo.add_period(AT, END, amount)


def test_scope_currency_duplicate_and_overlap(ledger):
    for scope in ("https://example.com", "a b", "", None):
        with pytest.raises(ValueError):
            Budgets(ledger.sessions, scope)
    repo = Budgets(ledger.sessions, "trusted")
    with pytest.raises(ValueError):
        repo.create(policy="p", currency="EUR")
    repo.create(policy="p")
    with pytest.raises(IntegrityError):
        repo.create(policy="other")
    period = repo.add_period(AT, END, Decimal(0))
    with pytest.raises(ValueError):
        repo.add_period(AT + timedelta(minutes=1), END, Decimal(1))
    with pytest.raises(ValueError):
        repo.add_period(END, AT, Decimal(1))
    with pytest.raises(ValueError):
        repo.add_period(AT.replace(tzinfo=None), END, Decimal(1))
    outsider = Budgets(ledger.sessions, "other")
    with pytest.raises(BudgetAdmissionError):
        outsider.inspect(period)
    assert repo.inspect(period)[0].available == 0
    assert repo.add_period(END, END + timedelta(days=1), Decimal(2)) != period


def test_fixed_period_limits_and_revision(ledger):
    tick = [AT - timedelta(microseconds=1)]
    ledger, repo, period = guarded(ledger, clock=lambda: tick[0])
    with pytest.raises(BudgetAdmissionError, match="Financial authorization"):
        reserve(ledger)
    tick[0] = AT
    _, call = reserve(ledger)
    assert repo.revise(period, capacity=Decimal("3"), revision=1) == 2
    assert repo.inspect(period)[0].commitment_overrun == 1
    with pytest.raises(BudgetAdmissionError):
        ledger.mark_dispatched(call)
    with pytest.raises(BudgetAdmissionError):
        repo.revise(period, capacity=Decimal("6"), revision=1)
    assert repo.revise(period, capacity=Decimal("6"), revision=2, close=True) == 3
    tick[0] = END
    with pytest.raises(BudgetAdmissionError):
        reserve(ledger)
    with pytest.raises(BudgetAdmissionError):
        repo.revise(period, capacity=Decimal("6"), revision=3)


def test_same_request_and_unique_attempt_constraints(ledger):
    ledger, repo, period = guarded(ledger)
    _, call = reserve(ledger)
    other = ledger.create_request("correlation", "trace")
    _, (saved,) = repo.inspect(period)
    for request in (other, saved.request_id):
        with pytest.raises(IntegrityError), ledger.sessions.begin() as session:
            session.add(Reservation(
                id=uuid4(), period_id=period, request_id=request, attempt_id=call,
                amount=saved.amount, known=saved.known, remaining=saved.remaining, proposal=saved.proposal,
                state=saved.state, reason=saved.reason, created_at=saved.created_at, updated_at=saved.updated_at,
                needs_refresh=False,
            ))
    with pytest.raises(IntegrityError), ledger.sessions.begin() as session:
        session.get(Reservation, saved.id).request_id = other


def test_budget_migration_round_trip_and_evidence_guard(ledger):
    with ledger.sessions() as session:
        engine = session.get_bind()
    migrate(engine, "007_idempotency", downgrade=True)
    assert "budgets" not in inspect(engine).get_table_names()
    migrate(engine, "008_budgets")
    assert "budget_periods" in inspect(engine).get_table_names()
    _, repo, period = guarded(ledger)
    with pytest.raises(RuntimeError, match="preserve budget evidence"):
        migrate(engine, "007_idempotency", downgrade=True)
    assert repo.verify_balance(period)
