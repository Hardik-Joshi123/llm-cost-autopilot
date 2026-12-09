"""Synthetic evidence for the disposable B24 browser application."""

from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID, uuid4

from llm_cost_router.auth.runtime import TenantRuntime
from llm_cost_router.benchmarking import adaptive_optimization as b21
from llm_cost_router.benchmarking.security_isolation import ProjectFixture, operator, provision, versioned_bundle
from llm_cost_router.core.request_context import RequestContext
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError, ReservationProposal
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.cost.ledger_evidence import AttemptEvidence, Purpose
from llm_cost_router.database.quality_audit import append_quality
from llm_cost_router.evaluation.contracts import ObservedModel, Versioned
from llm_cost_router.learning.adaptation import AdaptivePolicy, Context
from llm_cost_router.learning.feedback import LearningStore
from llm_cost_router.learning.registry import Snapshot
from llm_cost_router.learning.runtime import AdaptiveRuntime, RequestSnapshot
from llm_cost_router.router.decision import RoutingDecision, make_decision
from llm_cost_router.router.ranking import rank_candidates
from llm_cost_router.verification.escalation import AnswerIdentity, ConsideredCandidate, EscalationDecision


def parent(ledger: ProviderCallLedger) -> tuple[UUID, RequestContext]:
    context = RequestContext(request_id=uuid4().hex, trace_id=uuid4().hex)
    return ledger.create_request(context.request_id, context.trace_id), context


def attempt(
    ledger: ProviderCallLedger, identity: UUID, *, purpose: Purpose = "original", provider: str = "openai",
    model: str = "gpt-4o-mini", amount: str | None, hold: str | None = None, predecessor: UUID | None = None,
    decision: RoutingDecision | None = None, dispatch: bool = True,
) -> UUID:
    charge = Decimal(amount) if amount is not None else None
    estimate = Decimal(hold) if hold is not None else charge if charge is not None else Decimal(0)
    call = ledger.prepare_attempt(
        identity, purpose=purpose, provider=provider, requested_model=model, predecessor=predecessor, decision=decision,
        reservation=ReservationProposal(method="buffered_text_v1", expected=estimate, amount=estimate,
                                        input_tokens=4, output_cap=12, price_id="b24-fixture", provider=provider, model=model),
    )
    if dispatch:
        ledger.mark_dispatched(call)
        ledger.finalize(call, AttemptEvidence(
            status="completed", outcome="completed", reported_model=model, received_response=True, latency_ms=23,
            subtotal=charge, total=charge, currency="USD" if charge is not None else None,
            charge_status="calculated" if charge is not None else None,
        ))
    return call


def financial_fixture(app, tenant: TenantRuntime, fixture: ProjectFixture) -> None:
    scoped = tenant.services(fixture.actor(tenant))
    ledger = scoped.ledger
    learning = LearningStore(ledger.sessions, scoped.learning.scope, origin="synthetic")
    identity, correlation = parent(ledger)
    learning.enroll(identity, mode="unary", task="question_answering", complexity="low", synthetic=True)
    now = datetime.now(UTC)
    baseline = b21.baseline_policy()
    profiles = b21.profile(app, b21.body(), baseline, now)
    chosen = b21.selection(b21.CHEAP)
    ranking = rank_candidates(profiles, baseline, mode="unary", legacy=chosen, experimental_synthetic=True)
    registry, definition = versioned_bundle(tenant, fixture, "b24-browser-policy")
    definition = definition.model_copy(update={"adaptive": AdaptivePolicy(
        id="b24-browser-adaptive", scope=learning.scope.deployment, metric=b21.METRIC,
        weight=Decimal(".5"), maximum_adjustment=Decimal(".2"),
    )})
    version = operator(tenant, fixture).register_policy(definition)
    runtime = AdaptiveRuntime(registry, learning, synthetic=True)
    decision_id = uuid4()
    runtime.select(decision_id, identity, RequestSnapshot(Snapshot(version, 0, definition), now, None, "disabled"),
                   Context(cutoff=now, mode="unary", task="question_answering", complexity="low"),
                   ranking, profiles, chosen, None)
    decision = make_decision("shadow", correlation, chosen, ranking, feature_schema=profiles.feature_schema,
                             profile_version=profiles.version, identity=decision_id)
    original = attempt(ledger, identity, model=chosen.identity.native_model, amount="0.004", decision=decision)
    attempt(ledger, identity, model=chosen.identity.native_model, purpose="retry", amount="0.001", predecessor=original)
    ledger.close_foreground(identity, None, expects_verification=True)
    ledger.transition_verification(identity, "running")
    ref = attempt(ledger, identity, provider="gemini", model="gemini-flash", purpose="reference", amount=None, predecessor=original)
    attempt(ledger, identity, provider="anthropic", model="claude-sonnet", purpose="judge", amount="0.002", predecessor=ref)
    assessment = b21._assessment(identity, original, b21.label(False, now), "failed")
    append_quality(ledger.sessions, identity, original, "original_evaluation", assessment)
    target = ObservedModel(provider="anthropic", native_model="claude-sonnet")
    authorization = EscalationDecision(
        id=uuid4(), policy=Versioned(id="b24-fixture"), fingerprint="synthetic", accounting_id=identity,
        request_id=correlation.request_id, trace_id=correlation.trace_id, state="planned", reason="fixture",
        original=AnswerIdentity(attempt_id=original, alias=chosen.alias, outcome="completed",
                                requested=ObservedModel(provider="openai", native_model=chosen.identity.native_model)),
        quality=assessment.quality, delivery="undelivered", allowed_operations=3,
        target=ConsideredCandidate(alias="claude-sonnet", identity=target, reasons=()),
    )
    append_quality(ledger.sessions, identity, original, "authorization", authorization)
    escalation = attempt(ledger, identity, provider="anthropic", model=target.native_model, purpose="escalation",
                         amount="0.003", predecessor=original)
    ledger.transition_verification(identity, "completed")
    learning.receipt(identity, escalation, complete=True, delivery="json_sent", partial=False,
                     decision=decision.bind(identity, original), financial_denial=None)


def quality_fixture(tenant: TenantRuntime, fixture: ProjectFixture) -> None:
    scoped = tenant.services(fixture.actor(tenant))
    ledger, learning = scoped.ledger, scoped.learning
    for index in range(100):
        identity, _ = parent(ledger)
        learning.enroll(identity, mode="unary", task="question_answering", complexity="low", synthetic=True)
        answer = attempt(ledger, identity, amount="0") if index < 80 else None
        ledger.close_foreground(identity, None, expects_verification=False)
        learning.receipt(identity, answer, complete=answer is not None, delivery="json_sent" if answer else "failed",
                         partial=False, decision=None, financial_denial=None)
        if index < 50 and answer is not None:
            correct = index < 45
            evaluation = b21._assessment(identity, answer, b21.label(correct, datetime.now(UTC)), "passed" if correct else "failed")
            append_quality(ledger.sessions, identity, answer, "original_evaluation", evaluation)


def budget_fixtures(tenant: TenantRuntime) -> tuple[ProjectFixture, ProjectFixture]:
    a = provision(tenant, "Budget A", capacity="10")
    b = provision(tenant, "Budget B", capacity="20", parent=a)
    c = provision(tenant, "Budget exposure", capacity="10", parent=a)
    for fixture, amount, exposure in ((a, "3", False), (b, "7", False), (c, "1", True)):
        ledger = tenant.services(fixture.actor(tenant)).ledger
        identity, _ = parent(ledger)
        attempt(ledger, identity, amount=amount)
        ledger.close_foreground(identity, None, expects_verification=False)
        if exposure:
            unknown, _ = parent(ledger)
            attempt(ledger, unknown, amount=None, hold="2")
            ledger.close_foreground(unknown, None, expects_verification=False)
            pending, _ = parent(ledger)
            attempt(ledger, pending, amount=None, hold="3", dispatch=False)
    ledger = tenant.services(a.actor(tenant)).ledger
    denied, _ = parent(ledger)
    try:
        attempt(ledger, denied, amount=None, hold="8")
    except BudgetAdmissionError as error:
        assert error.reason == "capacity_unavailable"
    else:
        raise AssertionError("USD 8 hold should exceed the remaining USD 7")
    return a, b
