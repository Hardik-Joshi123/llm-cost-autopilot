from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from threading import Barrier
from uuid import uuid4

import pytest
from sqlalchemy import select

from llm_cost_router.cost.budget_proposal import BudgetAdmissionError, proposal_for
from llm_cost_router.cost.ledger import LedgerConflict
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.database.ledger_models import ProviderCall
from llm_cost_router.database.job_guard import active_claim
from llm_cost_router.workers.repository import Jobs
from test_budget_model import guarded, proposal, reserve
from test_provider_call_ledger import evidence


def competing(ledger, amounts):
    barrier = Barrier(len(amounts))
    parents = [ledger.create_request(uuid4().hex, "trace") for _ in amounts]

    def authorize(pair):
        request, amount = pair
        barrier.wait(timeout=10)
        try:
            return reserve(ledger, amount, request=request)
        except BudgetAdmissionError as exc:
            assert ledger.snapshot(request)[0].attempt_count == 0
            return exc.reason

    with ThreadPoolExecutor(max_workers=len(amounts)) as pool:
        return list(pool.map(authorize, zip(parents, amounts, strict=True)))


@pytest.mark.parametrize(("limit", "unit"), [("10", "4"), ("1e-35", "4e-36")])
def test_independent_transactions_compete_for_same_capacity(ledger, limit, unit):
    ledger, repo, period = guarded(ledger, limit)
    results = competing(ledger, [unit] * 3)
    assert results.count("capacity_unavailable") == 1
    admitted = [item for item in results if isinstance(item, tuple)]
    assert len(admitted) == 2
    assert repo.inspect(period)[0].held == Decimal(unit) * 2
    _, first = admitted[0]
    ledger.mark_dispatched(first)
    ledger.finalize(first, evidence(str(Decimal(unit) * Decimal(".75"))))
    balance, _ = repo.inspect(period)
    assert balance.held == Decimal(unit) and balance.spent == Decimal(unit) * Decimal(".75")
    assert balance.raw_available == Decimal(limit) - balance.held - balance.spent
    assert repo.verify_balance(period)


def test_exact_boundary_and_repeated_acquisition(ledger):
    ledger, repo, period = guarded(ledger, "4")
    parent, call = reserve(ledger)
    _, (reserved,) = repo.inspect(period)
    with ledger.sessions.begin() as session:
        row = session.get(ProviderCall, call)
        assert repo.reserve(session, row, proposal()) == reserved.id
        with pytest.raises(BudgetAdmissionError):
            repo.reserve(session, row, proposal("3"))
    with pytest.raises(LedgerConflict):
        reserve(ledger, request=parent)
    with pytest.raises(BudgetAdmissionError):
        reserve(ledger, "1e-26")
    # Zero is valid evidence and can be authorized at the exact boundary.
    _, zero = reserve(ledger, "0")
    ledger.mark_dispatched(zero)
    ledger.finalize(zero, evidence("0"))
    assert repo.inspect(period)[0].available == 0


def test_rolled_back_attempt_cannot_authorize_dispatch(ledger, monkeypatch):
    ledger, repo, period = guarded(ledger)
    request = ledger.create_request("rollback", "trace")
    original = repo.reserve

    def rolled_back(*args):
        original(*args)
        raise RuntimeError("fail after durable writes, before commit")

    monkeypatch.setattr(repo, "reserve", rolled_back)
    with pytest.raises(RuntimeError):
        reserve(ledger, request=request)
    assert ledger.snapshot(request)[0].attempt_count == 0
    assert repo.inspect(period)[1] == ()
    with pytest.raises(BudgetAdmissionError):
        ledger.prepare_attempt(request, purpose="original", provider="openai", requested_model="gpt-4o")
    with pytest.raises(LedgerConflict):
        ledger.mark_dispatched(uuid4())
    with pytest.raises(BudgetAdmissionError):
        proposal_for(None, None)


@pytest.mark.parametrize("action", ["settlement", "capacity_change"])
def test_competing_capacity_updates_preserve_coherent_balance(ledger, action):
    ledger, repo, period = guarded(ledger, "4")
    _, first = reserve(ledger)
    if action == "settlement":
        ledger.mark_dispatched(first)
    barrier = Barrier(2)

    def adjust():
        barrier.wait(timeout=10)
        if action == "settlement":
            return ledger.finalize(first, AttemptEvidence(status="completed", currency="USD",
                                   total=Decimal("3"), charge_status="calculated"))
        return repo.revise(period, capacity=Decimal("5"), revision=1)

    def authorize():
        barrier.wait(timeout=10)
        try:
            return reserve(ledger, "1")[1]
        except BudgetAdmissionError:
            return None

    with ThreadPoolExecutor(2) as pool:
        changed, acquired = pool.submit(adjust), pool.submit(authorize)
        assert changed.result(timeout=20)
        second = acquired.result(timeout=20)
    if second is None:
        reserve(ledger, "1")
    with ledger.sessions() as session:
        assert len(session.scalars(select(ProviderCall.id)).all()) == 2
    assert repo.inspect(period)[0].available == 0
    assert repo.verify_balance(period)


def test_reaped_worker_cannot_reserve_new_capacity(ledger):
    ledger, repo, period = guarded(ledger)
    parent, original = reserve(ledger)
    ledger.mark_dispatched(original)
    ledger.finalize(original, evidence("3").model_copy(update={"outcome": "completed"}))
    now = [datetime.now(UTC)]
    jobs = Jobs(ledger, guarded=True, clock=lambda: now[0])
    job = uuid4()
    jobs.schedule(job, parent, original, None, policy_id="test", fingerprint="0" * 64,
                  payload=b"opaque", queue_seconds=90, execution_seconds=2)
    owner = jobs.claim(job)
    assert owner is not None
    now[0] += timedelta(seconds=40)
    assert jobs.reap() == {"interrupted": 1}
    token = active_claim.set(owner.token)
    try:
        with pytest.raises(LedgerConflict):
            ledger.prepare_attempt(parent, purpose="reference", provider="openai", requested_model="gpt-4o",
                                   predecessor=original, reservation=proposal())
    finally:
        active_claim.reset(token)
    assert len(repo.inspect(period)[1]) == 1
    assert repo.verify_balance(period)
