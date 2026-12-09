"""Advisory financial filtering inside the B11 ranking and audit flow."""

from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
import json
from typing import Literal, cast
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.budget.policy import public_denial
from llm_cost_router.cost.activation import PricingConfiguration
from llm_cost_router.cost.budget import Budgets, _balance
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError, ReservationProposal
from llm_cost_router.cost.estimation import estimate_cost
from llm_cost_router.cost.ledger_evidence import EvidenceModel
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.database.budget_models import Budget, BudgetPeriod
from llm_cost_router.database.budget_policy_models import BudgetRoutingRecord
from llm_cost_router.database.session import get_db_session
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.providers.interface import ProviderRequest
from llm_cost_router.reliability.circuit import CircuitState
from llm_cost_router.router.decision import RoutingDecision
from llm_cost_router.router.eligibility import ModelIdentity
from llm_cost_router.router.profiles import CandidateProfiles
from llm_cost_router.router.ranking import RankedCandidate, Ranking, Selection, rank_candidates


class BudgetSnapshot(EvidenceModel):
    budget_id: UUID
    period_id: UUID
    revision: int
    at: datetime
    currency: Literal["USD"] = "USD"
    capacity: Decimal
    spent: Decimal
    held: Decimal
    exposed: Decimal
    raw_available: Decimal
    available: Decimal
    blocked: bool
    unresolved: bool


def snapshot(budgets: Budgets) -> BudgetSnapshot:
    when = budgets.clock()
    if when.utcoffset() is None:
        raise ValueError("Budget snapshots require a time zone.")
    when = when.astimezone(UTC)
    with get_db_session(budgets.sessions) as session:
        rows = session.execute(select(Budget, BudgetPeriod).join(BudgetPeriod).where(
            Budget.scope == budgets.scope, BudgetPeriod.starts_at <= when, BudgetPeriod.ends_at > when,
            BudgetPeriod.closed.is_(False),
        ).limit(2)).all()
        if len(rows) != 1:
            raise public_denial("period_unavailable")
        budget, period = rows[0]
        balance = _balance(period)
        return BudgetSnapshot(
            budget_id=budget.id, period_id=period.id, revision=period.revision, at=when, capacity=balance.capacity,
            spent=balance.spent, held=balance.held, exposed=balance.exposed, raw_available=balance.raw_available,
            available=balance.available, blocked=balance.blocked, unresolved=budgets._unresolved(session, budget.id),
        )


FinancialReason = Literal["fits_snapshot", "capacity_unavailable", "price_unavailable", "estimate_unavailable",
                          "charge_bound_unavailable", "unresolved_exposure", "period_reconciliation_required",
                          "provider_transition_not_authorized", "circuit_open"]


class CandidateFinancial(EvidenceModel):
    alias: str
    identity: ModelIdentity
    proposal: ReservationProposal | None
    reason: FinancialReason


class RoutingFinance(EvidenceModel):
    version: Literal["budget-routing-v1"] = "budget-routing-v1"
    policy_fingerprint: str
    snapshot: BudgetSnapshot
    preferred: Selection
    selected: Selection | None
    candidates: tuple[CandidateFinancial, ...]

    def rejection(self) -> BudgetAdmissionError | None:
        # An operational block remains distinct from the financial reasons.
        causes = {row.reason for row in self.candidates} - {"provider_transition_not_authorized", "circuit_open"}
        if not causes:
            return None
        for code in ("period_reconciliation_required", "unresolved_exposure", "charge_bound_unavailable",
                     "capacity_unavailable", "price_unavailable", "estimate_unavailable"):
            if code in causes:
                return public_denial(code)
        return None


def classify(budgets: Budgets, observed: BudgetSnapshot, proposal: ReservationProposal) -> str:
    if observed.blocked:
        return "period_reconciliation_required"
    if reason := budgets.policy_reason(proposal, observed.unresolved):
        return reason
    return "capacity_unavailable" if proposal.amount > observed.raw_available else "fits_snapshot"


def rank_financially(
    baseline: Ranking, profiles: CandidateProfiles, budgets: Budgets, body: CompletionRequest,
    legacy: Selection, pricing: PricingConfiguration, registry: PricingRegistry, *,
    experimental_synthetic: bool = False, circuit: Callable[[tuple[str, str]], CircuitState] | None = None,
) -> tuple[Ranking, RoutingFinance]:
    preferred = baseline.selected
    assert preferred is not None and budgets.policy is not None
    fingerprint = budgets.policy.fingerprint
    observed = snapshot(budgets)
    evidence: list[CandidateFinancial] = []

    def consider(row: RankedCandidate) -> bool:
        alias, identity = row.eligibility.alias, row.eligibility.identity
        quote = None
        if identity.provider != preferred.identity.provider:
            reason = "provider_transition_not_authorized"
        elif circuit is not None and circuit((identity.provider, identity.native_model)) == "open":
            reason = "circuit_open"
        else:
            model = MODEL_REGISTRY[alias]
            request = ProviderRequest(
                model=identity.native_model, prompt=body.prompt, messages=body.messages,
                system_instruction=body.system_instruction, temperature=body.temperature,
                max_tokens=body.max_tokens or model.max_output_tokens, stop_sequences=body.stop_sequences,
            )
            estimate = estimate_cost(model, request, registry=registry, context=pricing.context_for(identity.provider, identity.native_model),
                                     at=observed.at, revision=identity.revision)
            try:
                quote = budgets.proposal(estimate, request)
            except BudgetAdmissionError as error:
                reason = error.reason
            else:
                reason = classify(budgets, observed, quote)
        evidence.append(CandidateFinancial(alias=alias, identity=identity, proposal=quote, reason=cast(FinancialReason, reason)))
        return reason == "fits_snapshot"

    ranking = rank_candidates(profiles, baseline.policy, mode=baseline.mode, legacy=legacy,
                              experimental_synthetic=experimental_synthetic, financial_filter=consider)
    return ranking, RoutingFinance(policy_fingerprint=fingerprint, snapshot=observed, preferred=preferred,
                                   selected=ranking.selected, candidates=tuple(evidence))


def persist_plan(budgets: Budgets, decision: RoutingDecision, finance: RoutingFinance) -> None:
    result = "planned" if finance.selected is not None else "denied"
    failure = finance.rejection() if finance.selected is None else None
    payload = finance.model_dump(mode="json")
    # A denial can leave no provider attempt, so it has no B11 attempt-bound
    # record. Preserve the policy checks and predictions on its advisory too.
    payload["ranking"] = decision.ranking.model_dump(mode="json") if decision.ranking else None
    if len(json.dumps(payload, separators=(",", ":")).encode("utf8")) > 262144:
        raise ValueError("Budget decision evidence exceeds its bound.")
    with get_db_session(budgets.sessions) as session:
        session.add(BudgetRoutingRecord(
            id=decision.id, period_id=finance.snapshot.period_id, created_at=finance.snapshot.at,
            result=result, reason=failure.reason if failure else "no_viable_candidate" if result == "denied" else None,
            payload=payload,
        ))


def persist_result(
    session: Session, identity: UUID, request_id: UUID | None, *, attempt_id: UUID | None = None, reason: str | None = None,
) -> bool:
    result = "reserved" if attempt_id is not None else "denied"
    return session.scalar(update(BudgetRoutingRecord).where(
        BudgetRoutingRecord.id == identity, BudgetRoutingRecord.result == "planned",
    ).values(result=result, request_id=request_id, attempt_id=attempt_id, reason=reason)
        .returning(BudgetRoutingRecord.id)) is not None


def record_denial(budgets: Budgets, identity: UUID, request_id: UUID, reason: str) -> None:
    with get_db_session(budgets.sessions) as session:
        persist_result(session, identity, request_id, reason=reason)
