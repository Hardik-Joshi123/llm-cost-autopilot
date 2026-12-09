from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import json
import sys
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from llm_cost_router.api.app import create_app
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.cost.calculation import calculate_actual_cost
from llm_cost_router.cost.ledger import LedgerConflict
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.cost.reconciliation import apply_correction, evidence_input, fingerprint, inspect_request, preview
from llm_cost_router.database.ledger_models import ReconciliationRecord
from llm_cost_router.providers.usage import normalize_usage
from test_pricing_activation import CONTEXT
from test_pricing_registry import record
from test_provider_call_ledger import make_original
from test_request_cost_aggregation import finish
from scripts import reconcile_costs

AT = datetime(2026, 5, 1, tzinfo=UTC)
LATER = AT + timedelta(days=1)
SYNTHETIC_PRICE = record(
    provider="anthropic", native_model="sonnet", rates={"standard_input": "2", "standard_output": "8", "cached_input": "0.1"},
)


def results(ledger):
    with ledger.sessions() as session:
        return list(session.scalars(select(ReconciliationRecord)))


def make_call(ledger, parent=None, *, purpose="original", receipt="synthetic-receipt", usage=None):
    parent = parent or ledger.create_request("same-caller", "same-trace")
    call = ledger.prepare_attempt(parent, purpose=purpose, provider="anthropic", requested_model="sonnet")
    ledger.mark_dispatched(call, AT)
    actual = calculate_actual_cost("anthropic", "sonnet", "sonnet", usage, registry=PricingRegistry(records=(SYNTHETIC_PRICE,)),
                                   context=CONTEXT, started_at=AT)
    evidence = AttemptEvidence.capture("completed", actual, usage, received_response=True, outcome="completed",
                                       provider_response_id=receipt)
    return parent, call, evidence


def usage_input(parent, **data):
    return evidence_input.validate_python({
        "kind": "external_usage", "source": "synthetic-export", "evidence_id": "usage-001", "observed_at": LATER,
        "accounting_id": parent, "provider": "anthropic", "receipt": "synthetic-receipt",
        "native_model": "sonnet", "dispatched_at": AT, "input_tokens": 1000, "output_tokens": 125,
        "cached_read": 0, "cache_creation": 0, **data,
    })


def observed_usage():
    return normalize_usage("anthropic", input_tokens=1000, output_tokens=125,
                           raw_usage={"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0})


def inspect(ledger, parent, now=LATER):
    return inspect_request(ledger, parent, now=now, stale_after=timedelta(minutes=60))


def test_recover_missing_judge_usage_using_only_stored_price_and_original_evidence(ledger):
    parent, original = make_original(ledger)
    finish(ledger, original, "0.001")
    ledger.close_foreground(parent, None, expects_verification=True)
    ledger.transition_verification(parent, "running")
    reference = ledger.prepare_attempt(parent, purpose="reference", provider="anthropic", requested_model="sonnet")
    finish(ledger, reference, "0.006")
    _, judge, evidence = make_call(ledger, parent, purpose="judge")
    ledger.finalize(judge, evidence)
    supplied = usage_input(parent)
    assert aggregate_request(ledger, parent).status == "pending_verification"
    assert aggregate_request(ledger, parent).known_subtotal == Decimal("0.007")
    assert "usage_missing" in {item.code for item in inspect(ledger, parent)}
    decision = preview(ledger, supplied)
    assert decision.attempt_id == judge and decision.effective_total == Decimal("0.003")
    assert results(ledger) == []
    identity = apply_correction(ledger, supplied, approved_by="test-operator")
    assert apply_correction(ledger, supplied, approved_by="test-operator") == identity
    assert preview(ledger, supplied).status == "duplicate"
    assert aggregate_request(ledger, parent).total is None
    ledger.transition_verification(parent, "completed")
    summary = aggregate_request(ledger, parent)
    assert summary.total == Decimal("0.010") and summary.counts.unpriced == 0 and summary.reconciled_attempts == 1
    saved = results(ledger)[0]
    assert saved.id == identity and saved.approved_by == "test-operator"
    assert saved.effective["price"]["rates"]["standard_input"] == "2"
    assert ledger.snapshot(parent)[1][-1].evidence == evidence.model_dump(mode="json")
    app = create_app()
    app.state.pricing_registry = PricingRegistry(records=(record(
        provider="anthropic", native_model="sonnet", rates={"standard_input": "200", "standard_output": "800"},
    ),))
    current_price = calculate_actual_cost("anthropic", "sonnet", "sonnet", observed_usage(),
                                          registry=app.state.pricing_registry, context=CONTEXT, started_at=AT)
    assert current_price.total == Decimal("0.300")
    assert aggregate_request(ledger, parent).total == Decimal("0.010")
    assert not [item for item in inspect(ledger, parent) if item.attempt_id == judge]
    with pytest.raises(LedgerConflict):
        apply_correction(ledger, usage_input(parent, output_tokens=2), approved_by="test-operator")


def test_history_inspection_and_arithmetic_correction(ledger):
    parent, identity, evidence = make_call(ledger, usage=observed_usage())
    altered = evidence.model_copy(update={"subtotal": Decimal("0.009"), "total": Decimal("0.009")})
    ledger.finalize(identity, altered)
    ledger.close_foreground(parent, None, expects_verification=False)
    assert {issue.code for issue in inspect(ledger, parent)} == {"subtotal_mismatch", "total_mismatch"}
    assert aggregate_request(ledger, parent).total == Decimal("0.009")
    row = ledger.snapshot(parent)[1][0]
    approved = evidence_input.validate_python({
        "kind": "recompute", "source": "internal-review", "evidence_id": "bad-math", "accounting_id": parent,
        "observed_at": LATER, "attempt_id": identity, "original_sha256": fingerprint(row),
    })
    assert preview(ledger, approved).effective_total == Decimal("0.003")
    apply_correction(ledger, approved, approved_by="operator")
    assert aggregate_request(ledger, parent).total == Decimal("0.003")
    assert ledger.snapshot(parent)[1][0].evidence["total"] == "0.009"
    assert not inspect(ledger, parent)


def test_missing_historical_component_rate_cannot_create_a_partial_complete_total(ledger):
    parent, identity, evidence = make_call(ledger, usage=observed_usage())
    price = evidence.price.model_copy(update={"rates": evidence.price.rates.model_copy(update={"standard_output": None})})
    components = tuple(c.model_copy(update={"rate_per_million": None}) if c.category == "standard_output" else c
                       for c in evidence.components)
    ledger.finalize(identity, evidence.model_copy(update={"price": price, "components": components}))
    ledger.close_foreground(parent, None, expects_verification=False)
    row = ledger.snapshot(parent)[1][0]
    approval = evidence_input.validate_python({
        "kind": "recompute", "source": "internal-review", "evidence_id": "absent-historical-rate", "accounting_id": parent,
        "observed_at": LATER, "attempt_id": identity, "original_sha256": fingerprint(row),
    })
    assert "component_mismatch" in {issue.code for issue in inspect(ledger, parent)}
    assert preview(ledger, approval).status == "insufficient_evidence"
    with pytest.raises(LedgerConflict):
        apply_correction(ledger, approval, approved_by="operator")
    assert not results(ledger)


def test_billing_population_scope_and_currency_are_separate(ledger):
    parent, call, evidence = make_call(ledger, usage=observed_usage())
    ledger.finalize(call, evidence)
    ledger.close_foreground(parent, None, expects_verification=False)
    base = {**usage_input(parent).model_dump(exclude={"kind", "input_tokens", "output_tokens", "total_tokens",
                                                     "cached_read", "cache_creation", "cache_write_5m", "cache_write_1h",
                                                     "thoughts", "tool_prompt"}), "evidence_id": "invoice",
            "kind": "external_charge", "amount": "0.04", "currency": "USD", "scope": "provider_invoice_charge"}
    supplied = evidence_input.validate_python(base)
    assert preview(ledger, supplied).comparison == "not_comparable"
    assert preview(ledger, evidence_input.validate_python({**base, "currency": "EUR"})).status == "incompatible_currency"
    apply_correction(ledger, supplied, approved_by="operator")
    assert aggregate_request(ledger, parent).total == Decimal("0.003")
    assert aggregate_request(ledger, parent).billing_observations == 1
    aggregate = {"kind": "aggregate_charge", "source": "fixture", "evidence_id": "population", "observed_at": LATER,
                 "provider": "anthropic", "interval_start": AT, "interval_end": LATER,
                 "amount": "0.003", "currency": "USD", "scope": "supported_token_charges"}
    assert preview(ledger, evidence_input.validate_python(aggregate)).status == "unmatched"
    exact = evidence_input.validate_python({**aggregate, "attempt_ids": [call]})
    assert preview(ledger, exact).comparison == "equal"
    with pytest.raises(LedgerConflict):
        apply_correction(ledger, exact, approved_by="operator")
    assert len(results(ledger)) == 1


def test_stale_attempts_are_candidates_and_only_prepared_can_be_excluded(ledger):
    parent, root = make_original(ledger)
    assert {item.code for item in inspect(ledger, parent, datetime.now(UTC))} == {"prepared"}
    orphan = ledger.prepare_attempt(parent, purpose="retry", predecessor=root, provider="openai", requested_model="gpt-4o")
    ledger.mark_dispatched(orphan, AT)
    ledger.close_foreground(parent, None, expects_verification=True)
    future = datetime.now(UTC) + timedelta(days=2)
    assert {"stale_prepared", "stale_dispatch", "stale_verification"} <= {item.code for item in inspect(ledger, parent, future)}
    for row in ledger.snapshot(parent)[1]:
        evidence = evidence_input.validate_python({
            "kind": "confirm_not_dispatched", "source": "fixture", "evidence_id": row.id.hex, "observed_at": future,
            "accounting_id": parent, "attempt_id": row.id, "original_sha256": fingerprint(row),
        })
        if row.id == root:
            apply_correction(ledger, evidence, approved_by="operator")
            with pytest.raises(LedgerConflict):
                ledger.mark_dispatched(root)
            assert ledger.snapshot(parent)[1][0].status == "prepared"
        else:
            with pytest.raises(LedgerConflict):
                apply_correction(ledger, evidence, approved_by="operator")
    assert aggregate_request(ledger, parent).status == "pending_verification"
    assert aggregate_request(ledger, parent).counts.pending == 1


def test_ambiguous_unmatched_and_cross_request_usage_cannot_apply(ledger):
    parent, call, evidence = make_call(ledger)
    ledger.finalize(call, evidence)
    other, other_call, other_evidence = make_call(ledger)
    ledger.finalize(other_call, other_evidence)
    assert preview(ledger, usage_input(parent)).attempt_id == call
    assert preview(ledger, usage_input(uuid4())).status == "unmatched"
    ledger.close_foreground(parent, None, expects_verification=True)
    ledger.transition_verification(parent, "running")
    _, duplicate, second = make_call(ledger, parent, purpose="judge")
    ledger.finalize(duplicate, second)
    assert preview(ledger, usage_input(parent)).status == "ambiguous"
    with pytest.raises(LedgerConflict):
        apply_correction(ledger, usage_input(parent), approved_by="operator")
    assert results(ledger) == []


@pytest.mark.parametrize("override", [
    {"input_tokens": -1}, {"output_tokens": True}, {"dispatched_at": "2026-05-01T00:00:00"},
    {"secret": "private data"}, {"source": "https://user:pw@host"},
])
def test_evidence_rejects_malformed_unsafe_fields(override):
    with pytest.raises(ValidationError):
        usage_input(uuid4(), **override)


def test_competing_apply_is_idempotent_and_preserves_terms(ledger):
    parent, call, evidence = make_call(ledger)
    ledger.finalize(call, evidence)
    supplied = usage_input(parent)

    def save(_):
        return apply_correction(ledger, supplied, approved_by="operator")

    with ThreadPoolExecutor(2) as pool:
        inserted = list(pool.map(save, [0, 1]))
    assert inserted[0] == inserted[1]
    assert len(results(ledger)) == 1
    assert "raw_response" not in json.dumps(results(ledger)[0].effective)


def test_operator_preview_and_apply_keep_billing_separate_and_reject_unsafe_data(ledger, tmp_path, monkeypatch, capsys):
    parent, call, evidence = make_call(ledger)
    ledger.finalize(call, evidence)
    ledger.close_foreground(parent, None, expects_verification=False)
    supplied = usage_input(parent)
    apply_correction(ledger, supplied, approved_by="operator")
    charge = {
        **supplied.model_dump(mode="json", include={"accounting_id", "provider", "receipt", "native_model",
                                                    "dispatched_at", "observed_at", "source"}),
        "kind": "external_charge", "evidence_id": "exact-tokens", "amount": "0.003", "currency": "USD",
        "scope": "supported_token_charges",
    }
    path = tmp_path / "evidence.json"
    monkeypatch.setattr(reconcile_costs, "get_session_factory", lambda: ledger.sessions)
    monkeypatch.setattr(sys, "argv", ["reconcile_costs.py", "preview", str(path)])
    path.write_text(json.dumps({**charge, "raw_invoice": "sensitive invoice contents"}))
    assert reconcile_costs.main() == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "sensitive invoice contents" not in captured.err
    path.write_text(json.dumps(charge))
    assert reconcile_costs.main() == 0
    assert json.loads(capsys.readouterr().out)["comparison"] == "equal"
    assert len(results(ledger)) == 1
    monkeypatch.setattr(sys, "argv", ["reconcile_costs.py", "apply", str(path), "--approve", "operator"])
    assert reconcile_costs.main() == 0
    assert "correction_id" in json.loads(capsys.readouterr().out)
    assert aggregate_request(ledger, parent).total == Decimal("0.003")
    assert aggregate_request(ledger, parent).billing_observations == 1
    assert {row.slot for row in results(ledger)} == {"accounting", "billing"}
