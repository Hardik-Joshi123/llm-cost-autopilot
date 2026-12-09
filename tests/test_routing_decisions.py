from uuid import uuid4

import pytest
from sqlalchemy import inspect

from llm_cost_router.core.request_context import RequestContext
from llm_cost_router.cost.ledger import LedgerConflict
from llm_cost_router.database.routing_decisions import load_decision
from llm_cost_router.router.decision import make_decision
from llm_cost_router.router.ranking import Selection
from test_ledger_migrations import migrate
from test_model_ranking import rank


def new_decision(mode="intelligent", context=None):
    ranking = rank()
    alternate = next(row.eligibility for row in ranking.candidates if row.eligibility.alias == "b")
    legacy = Selection(alias=alternate.alias, identity=alternate.identity)
    return make_decision(mode, context or RequestContext(uuid4().hex, uuid4().hex), legacy, ranking,
                         feature_schema="request-features-v1", profile_version="candidate-profiles-v1")


def test_explanation_and_hypothetical_are_separate():
    shadow = new_decision("shadow")
    active = new_decision()
    assert shadow.execution_target.alias == "b" and shadow.hypothetical.alias == "a"
    assert active.execution_target.alias == "a" and active.hypothetical is None
    assert shadow.diagnostics()["agrees"] is False
    assert active.diagnostics()["policy_fingerprint"] == active.ranking.policy.fingerprint
    assert active.ranking.reason_codes == ("highest_policy_utility",)
    assert "price_id" not in shadow.diagnostics()
    assert '"prompt":' not in shadow.model_dump_json()


def test_unsafe_control_plane_labels_do_not_serialize(monkeypatch):
    from llm_cost_router import settings

    decision = new_decision()
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "fixture-price-a")
    with pytest.raises(ValueError, match="Unsafe identifier"):
        decision.bind(uuid4(), uuid4())


def test_durable_association_and_duplicate_protection(ledger):
    decision = new_decision()
    target = decision.execution_target.identity
    parents = [ledger.create_request(decision.request_id, decision.trace_id) for _ in range(2)]
    attempt = ledger.prepare_attempt(parents[0], purpose="original", provider=target.provider,
                                     requested_model=target.native_model, decision=decision)
    assert load_decision(ledger.sessions, parents[0]) == decision.bind(parents[0], attempt)
    assert load_decision(ledger.sessions, parents[1]) is None
    with pytest.raises(LedgerConflict):
        ledger.prepare_attempt(parents[0], purpose="original", provider=target.provider,
                               requested_model=target.native_model, decision=decision)
    with pytest.raises(LedgerConflict, match="does not match"):
        ledger.prepare_attempt(parents[1], purpose="original", provider=target.provider,
                               requested_model="some-other-model", decision=decision)
    assert ledger.snapshot(parents[1])[0].attempt_count == 0
    assert ledger.snapshot(parents[1])[1] == ()


def test_routing_migration_downgrade_preserves_attempts(ledger):
    with ledger.sessions() as session:
        engine = session.get_bind()
    decision = new_decision()
    parent = ledger.create_request(decision.request_id, decision.trace_id)
    target = decision.execution_target.identity
    attempt = ledger.prepare_attempt(parent, purpose="original", provider=target.provider,
                                     requested_model=target.native_model, decision=decision)
    migrate(engine, "003_cost_reconciliation", downgrade=True)
    assert "routing_decisions" not in inspect(engine).get_table_names()
    assert "reconciliation_records" in inspect(engine).get_table_names()
    assert ledger.snapshot(parent)[1][0].id == attempt
    migrate(engine, "head")
    assert load_decision(ledger.sessions, parent) is None
    assert ledger.snapshot(parent)[1][0].id == attempt
