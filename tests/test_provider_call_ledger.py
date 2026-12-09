from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from threading import Barrier
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from llm_cost_router.cost.ledger import LedgerConflict
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.database.ledger_models import ProviderCall


def make_original(ledger, request_id=None):
    parent = request_id or ledger.create_request("caller-id", "trace-id")
    attempt = ledger.prepare_attempt(parent, purpose="original", provider="openai", requested_model="gpt-4o")
    return parent, attempt


def evidence(amount="0.00000000000000000001000000000000000000001"):
    return AttemptEvidence(status="completed", received_response=True, outcome="blocked", currency="USD",
                           total=Decimal(amount), subtotal=Decimal(amount), charge_status="calculated")


def test_request_identity_schema_and_exact_monetary_round_trip(ledger):
    parent, attempt = make_original(ledger)
    other, other_attempt = make_original(ledger)
    assert parent != other and attempt != other_attempt
    header, calls = ledger.snapshot(parent)
    assert header.request_id == ledger.snapshot(other)[0].request_id == "caller-id"
    assert header.trace_id == "trace-id" and [call.id for call in calls] == [attempt]
    assert calls[0].status == "prepared"
    ledger.mark_dispatched(attempt)
    assert ledger.snapshot(parent)[1][0].status == "dispatched"
    terminal = evidence()
    ledger.finalize(attempt, terminal)
    row = ledger.snapshot(parent)[1][0]
    assert row.status == "completed" and row.dispatched_at is not None and row.finalized_at is not None
    assert isinstance(row.evidence["total"], str)
    assert AttemptEvidence.model_validate(row.evidence) == terminal
    with ledger.sessions() as session:
        schema = inspect(session.get_bind())
        assert {"requests", "provider_calls", "infrastructure_baseline"} <= set(schema.get_table_names())
        assert any(fk["referred_table"] == "requests" for fk in schema.get_foreign_keys("provider_calls"))


def test_terminal_transitions_preserve_existing_evidence(ledger):
    parent, attempt = make_original(ledger)
    with pytest.raises(LedgerConflict):
        ledger.finalize(attempt, evidence("1"))
    ledger.mark_dispatched(attempt)
    first = evidence("0")
    ledger.finalize(attempt, first)
    finalized = ledger.snapshot(parent)[1][0].finalized_at
    ledger.finalize(attempt, evidence("0.00"))
    with pytest.raises(LedgerConflict):
        ledger.finalize(attempt, evidence("1"))
    with pytest.raises(LedgerConflict):
        ledger.mark_dispatched(attempt)
    current = ledger.snapshot(parent)[1][0]
    assert current.finalized_at == finalized and current.evidence["total"] == "0"


@pytest.mark.parametrize("state", ["provider_failure", "timeout", "cancelled", "incomplete", "not_dispatched"])
def test_failure_and_missing_charge_are_round_tripped(ledger, state):
    parent, attempt = make_original(ledger)
    if state != "not_dispatched":
        ledger.mark_dispatched(attempt)
    terminal = AttemptEvidence(status=state, error_code="FIXTURE_ERROR")
    ledger.finalize(attempt, terminal)
    row = ledger.snapshot(parent)[1][0]
    assert AttemptEvidence.model_validate(row.evidence) == terminal
    assert (row.dispatched_at is None) == (state == "not_dispatched")
    assert row.evidence["total"] is None


@pytest.mark.parametrize("invalid", [2.5, "NaN", "Infinity", "-1"])
def test_invalid_amounts_cannot_be_persisted(invalid):
    with pytest.raises(ValidationError):
        AttemptEvidence.model_validate({
            "status": "completed", "currency": "USD", "total": invalid, "charge_status": "calculated",
        })


def test_rollback_and_database_fk(ledger):
    parent, first = make_original(ledger)
    _, unrelated = make_original(ledger)
    with pytest.raises(LedgerConflict):
        ledger.prepare_attempt(parent, purpose="retry", predecessor=unrelated, provider="openai", requested_model="gpt-4o")
    second = ledger.prepare_attempt(parent, purpose="retry", predecessor=first, provider="openai", requested_model="gpt-4o")
    assert ledger.snapshot(parent)[1][1].sequence == 2
    with pytest.raises(IntegrityError), ledger.sessions.begin() as session:
        attempt = session.get(ProviderCall, second)
        attempt.request_id = uuid4()
    assert ledger.snapshot(parent)[1][1].id == second


def test_concurrent_attempt_ordering_and_finalization(ledger):
    parent, original = make_original(ledger)
    ledger.mark_dispatched(original)

    def prepare(_index):
        return ledger.prepare_attempt(parent, purpose="retry", predecessor=original, provider="openai", requested_model="gpt-4o")

    with ThreadPoolExecutor(4) as pool:
        attempts = list(pool.map(prepare, range(6)))
        assert len(set(attempts)) == 6
        barrier = Barrier(2)

        def finalize(amount):
            barrier.wait(timeout=3)
            try:
                ledger.finalize(original, evidence(amount))
                return True
            except LedgerConflict:
                return False

        assert sorted(pool.map(finalize, ["1", "2"])) == [False, True]

    _, calls = ledger.snapshot(parent)
    assert [row.sequence for row in calls] == list(range(1, 8))
    assert calls[0].evidence["total"] in ("1", "2")


def test_verification_gates_future_calls_and_blocks_duplicate_claim(ledger):
    parent, _ = make_original(ledger)
    with pytest.raises(LedgerConflict):
        ledger.prepare_attempt(parent, purpose="reference", provider="anthropic", requested_model="sonnet")
    ledger.close_foreground(parent, 42, expects_verification=True)
    assert ledger.snapshot(parent)[0].verification == "scheduled"
    ledger.transition_verification(parent, "running")
    with pytest.raises(LedgerConflict):
        ledger.transition_verification(parent, "running")
    ledger.prepare_attempt(parent, purpose="reference", provider="anthropic", requested_model="sonnet")
    ledger.transition_verification(parent, "failed")
    with pytest.raises(LedgerConflict):
        ledger.prepare_attempt(parent, purpose="judge", provider="anthropic", requested_model="sonnet")
    assert ledger.snapshot(parent)[0].legacy_row_id == 42
