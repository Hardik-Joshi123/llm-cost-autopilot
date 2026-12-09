from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
from threading import Event

import pytest

from llm_cost_router.cost.aggregation import RequestCostSummary, aggregate_request
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from test_provider_call_ledger import make_original


def finish(ledger, attempt, charge=None, *, subtotal=None, state="completed", currency="USD"):
    ledger.mark_dispatched(attempt)
    result = AttemptEvidence(
        status=state, currency=currency if charge is not None or subtotal is not None else None,
        total=Decimal(charge) if charge is not None else None,
        subtotal=Decimal(subtotal) if subtotal is not None else None,
        charge_status="calculated" if charge is not None else "partial" if subtotal is not None else "missing_usage",
    )
    ledger.finalize(attempt, result)
    return result


@pytest.mark.parametrize("judge_priced", [True, False])
def test_durable_example_includes_every_purpose_exactly_once(ledger, judge_priced):
    identity, original = make_original(ledger)
    finish(ledger, original, "0.001")
    retry = ledger.prepare_attempt(identity, purpose="retry", predecessor=original, provider="openai", requested_model="gpt-4o")
    finish(ledger, retry, "0.002", state="provider_failure")
    fallback = ledger.prepare_attempt(identity, purpose="fallback", predecessor=retry, provider="gemini", requested_model="flash")
    finish(ledger, fallback, "0.004")
    assert aggregate_request(ledger, identity).status == "pending_execution"
    ledger.close_foreground(identity, 10, expects_verification=True)
    pending = aggregate_request(ledger, identity)
    assert pending.status == "pending_verification" and pending.total is None
    assert pending.generation_subtotal == Decimal("0.007")
    ledger.transition_verification(identity, "running")
    ref = ledger.prepare_attempt(identity, purpose="reference", provider="anthropic", requested_model="sonnet")
    finish(ledger, ref, "0.006")
    judge = ledger.prepare_attempt(identity, purpose="judge", provider="anthropic", requested_model="sonnet")
    terminal = finish(ledger, judge, "0.003" if judge_priced else None)
    assert aggregate_request(ledger, identity).status == "pending_verification"
    ledger.transition_verification(identity, "failed")
    ledger.finalize(judge, terminal)

    with localcontext() as ctx:
        ctx.prec = 2
        summary = aggregate_request(ledger, identity)
    assert summary.status == ("complete" if judge_priced else "partial")
    assert summary.known_subtotal == Decimal("0.016" if judge_priced else "0.013")
    assert summary.total == (Decimal("0.016") if judge_priced else None)
    assert summary.generation_subtotal == Decimal("0.007")
    assert summary.verification_subtotal == Decimal("0.009" if judge_priced else "0.006")
    assert summary.counts.recorded == 5 and summary.counts.failed == 1
    assert summary.counts.unpriced == int(not judge_priced)
    assert summary.by_purpose["fallback"] == Decimal("0.004")
    assert aggregate_request(ledger, identity) == summary


@pytest.mark.parametrize(("state", "amount", "partial", "status", "expected"), [
    ("completed", "0", None, "complete", "0"),
    ("provider_failure", None, None, "unknown", None),
    ("completed", None, "0.000000000000000000001", "partial", "0.000000000000000000001"),
    ("dispatched", None, None, "indeterminate", None),
    ("prepared", None, None, "indeterminate", None),
    ("not_dispatched", None, None, "no_dispatched_attempts", None),
])
def test_totals_distinguish_zero_unknown_and_in_progress(ledger, state, amount, partial, status, expected):
    identity, attempt = make_original(ledger)
    if state == "dispatched":
        ledger.mark_dispatched(attempt)
    elif state == "not_dispatched":
        ledger.finalize(attempt, AttemptEvidence(status="not_dispatched"))
    elif state != "prepared":
        finish(ledger, attempt, amount, subtotal=partial, state=state)
    ledger.close_foreground(identity, None, expects_verification=False)
    summary = aggregate_request(ledger, identity)
    assert summary.status == status and summary.known_subtotal == (Decimal(expected) if expected is not None else None)
    assert summary.total == (Decimal("0") if expected == "0" else None)


def test_currency_mixing_and_disabled_accounting_are_explicit(ledger):
    identity, original = make_original(ledger)
    finish(ledger, original, "2")
    fallback = ledger.prepare_attempt(
        identity, purpose="fallback", predecessor=original, provider="gemini", requested_model="flash",
    )
    finish(ledger, fallback, "3", currency="EUR")
    ledger.close_foreground(identity, None, expects_verification=False)
    result = aggregate_request(ledger, identity)
    assert result.status == "incompatible_currency"
    assert result.known_subtotal is None and result.total is None and result.by_purpose == {}
    assert RequestCostSummary(status="disabled").total is None


def test_snapshot_stays_pending_while_a_concurrent_verifier_creates_and_finalizes(ledger):
    identity, original = make_original(ledger)
    finish(ledger, original, "0.001")
    ledger.close_foreground(identity, None, expects_verification=True)
    created = Event()
    resume = Event()

    def background():
        ledger.transition_verification(identity, "running")
        reference = ledger.prepare_attempt(identity, purpose="reference", provider="anthropic", requested_model="sonnet")
        ledger.mark_dispatched(reference)
        created.set()
        assert resume.wait(timeout=5)
        ledger.finalize(reference, AttemptEvidence(
            status="completed", currency="USD", charge_status="calculated", total=Decimal("0.006"),
        ))
        ledger.transition_verification(identity, "completed")

    with ThreadPoolExecutor(1) as pool:
        work = pool.submit(background)
        try:
            assert created.wait(timeout=5)
            pending = aggregate_request(ledger, identity)
            assert pending.status == "pending_verification" and pending.counts.pending == 1
            assert pending.total is None
        finally:
            resume.set()
        work.result(timeout=5)
    assert aggregate_request(ledger, identity).total == Decimal("0.007")
