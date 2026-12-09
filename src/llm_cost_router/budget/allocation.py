"""Bounded effective-ledger attribution with one USD contribution per attempt."""

from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from sqlalchemy import inspect, select
from sqlalchemy.orm import aliased, sessionmaker, Session

from llm_cost_router.cost.budget import Budgets
from llm_cost_router.cost.ledger_evidence import AttemptEvidence, EvidenceModel, Purpose
from llm_cost_router.cost.money import ZERO, sum_known_amounts
from llm_cost_router.database.budget_models import Reservation
from llm_cost_router.database.identity_models import RequestOwner
from llm_cost_router.database.ledger_models import AccountingRequest, ProviderCall, ReconciliationRecord
from llm_cost_router.database.session import get_db_session


class Attribution(EvidenceModel):
    attempt: UUID
    request: UUID
    deployment: str | None
    period: UUID | None
    provider: str
    requested_model: str
    reported_model: str | None
    purpose: Purpose
    request_created_at: datetime
    authorized_at: datetime | None
    dispatched_at: datetime
    finalized_at: datetime | None
    correction: UUID | None
    corrected_at: datetime | None
    known_usd: Decimal | None
    complete_usd: Decimal | None
    protected_usd: Decimal | None
    unresolved: bool


class Allocation(EvidenceModel):
    currency: Literal["USD"] = "USD"
    attempts: tuple[Attribution, ...]
    known_cost_attempts: int
    incomplete_attempts: int
    unattributed_attempts: int
    corrected_attempts: int
    known_usd: Decimal | None
    complete_usd: Decimal | None
    protected_usd: Decimal | None
    by_provider: dict[str, Decimal]
    by_reported_model: dict[str, Decimal]
    by_purpose: dict[str, Decimal]


def _row(parent, call, reservation, correction, scope: str | None) -> Attribution:
    payload = correction.effective if correction is not None and correction.effective is not None else call.evidence
    evidence = AttemptEvidence.model_validate(payload) if payload is not None else None
    known, total = None, None
    if evidence is not None and evidence.currency == "USD":
        known = evidence.total if evidence.total is not None else evidence.subtotal
        if not set(evidence.separate_charges) - {"infrastructure_cost_unobserved"}:
            total = evidence.total
    return Attribution(
        attempt=call.id, request=call.request_id, deployment=scope, period=reservation.period_id if reservation else None,
        provider=call.provider, requested_model=call.requested_model, reported_model=evidence.reported_model if evidence else None,
        purpose=call.purpose, request_created_at=parent.created_at, authorized_at=reservation.created_at if reservation else None,
        dispatched_at=call.dispatched_at, finalized_at=call.finalized_at, correction=correction.id if correction else None,
        corrected_at=correction.applied_at if correction else None, known_usd=known, complete_usd=total,
        protected_usd=reservation.remaining if reservation else None, unresolved=total is None,
    )


def _summary(rows: tuple[Attribution, ...]) -> Allocation:
    def by(labels: tuple[str, ...]) -> dict[str, Decimal]:
        values: dict[str, list[Decimal]] = {}
        for label, row in zip(labels, rows, strict=True):
            if row.known_usd is not None:
                values.setdefault(label, []).append(row.known_usd)
        return {label: sum_known_amounts(parts) or ZERO for label, parts in values.items()}

    incomplete = sum(row.unresolved for row in rows)
    return Allocation(
        attempts=rows, known_cost_attempts=sum(row.known_usd is not None for row in rows),
        incomplete_attempts=incomplete, corrected_attempts=sum(row.correction is not None for row in rows),
        unattributed_attempts=sum(row.deployment is None for row in rows),
        known_usd=sum_known_amounts(row.known_usd for row in rows),
        complete_usd=None if incomplete else sum_known_amounts(row.complete_usd for row in rows) or ZERO,
        protected_usd=sum_known_amounts(row.protected_usd for row in rows),
        by_provider=by(tuple(row.provider for row in rows)),
        by_reported_model=by(tuple(f"{row.provider}/{row.reported_model or '[unreported]'}" for row in rows)),
        by_purpose=by(tuple(row.purpose for row in rows)),
    )


def _read(
    session: Session, *, scope: str | None, limit: int, period_id: UUID | None = None,
    request_id: UUID | None = None, provider: str | None = None, purpose: Purpose | None = None,
) -> tuple[Attribution, ...]:
    if not 1 <= limit <= 10000:
        raise ValueError("Allocation requires a bounded query.")
    correction = aliased(ReconciliationRecord)
    query = select(AccountingRequest, ProviderCall, Reservation, correction).join(
        ProviderCall, ProviderCall.request_id == AccountingRequest.id,
    ).outerjoin(Reservation, Reservation.attempt_id == ProviderCall.id).outerjoin(
        correction, (correction.attempt_id == ProviderCall.id) & (correction.slot == "accounting"),
    ).where(ProviderCall.dispatched_at.is_not(None))
    if scope is None:
        if request_id is None:
            raise ValueError("Unowned accounting inspection requires an exact durable request.")
        query = query.where(Reservation.id.is_(None))
        # Retain the trusted report on legacy schemas before the additive migration.
        if inspect(session.connection()).has_table(RequestOwner.__tablename__):
            query = query.where(~select(RequestOwner.request_id).where(RequestOwner.request_id == AccountingRequest.id).exists())
    else:
        query = query.where(Reservation.period_id == period_id)
    if request_id is not None:
        query = query.where(ProviderCall.request_id == request_id)
    if provider is not None:
        query = query.where(ProviderCall.provider == provider)
    if purpose is not None:
        query = query.where(ProviderCall.purpose == purpose)
    rows = session.execute(query.order_by(ProviderCall.created_at, ProviderCall.id).limit(limit + 1)).all()
    if len(rows) > limit:
        raise ValueError("Allocation exceeds the query limit; narrow its scope.")
    return tuple(_row(parent, call, reservation, fix, scope) for parent, call, reservation, fix in rows)


class Allocations:
    """Only a trusted, configured deployment may account for its periods."""

    def __init__(self, budgets: Budgets) -> None:
        self.budgets = budgets

    def period(
        self, period_id: UUID, *, limit: int = 500, request_id: UUID | None = None,
        provider: str | None = None, purpose: Purpose | None = None,
    ) -> Allocation:
        with get_db_session(self.budgets.sessions) as session:
            self.budgets._authorized_period(session, period_id)
            return _summary(_read(session, scope=self.budgets.scope, period_id=period_id, limit=limit,
                                  request_id=request_id, provider=provider, purpose=purpose))

    def verify(self, period_id: UUID, *, limit: int = 5000) -> bool:
        with get_db_session(self.budgets.sessions) as session:
            period = self.budgets._authorized_period(session, period_id)
            totals = _summary(_read(session, scope=self.budgets.scope, period_id=period_id, limit=limit))
            known = totals.known_usd or ZERO
            attributed = {row.attempt: row.known_usd or ZERO for row in totals.attempts}
            stored = session.execute(select(Reservation.attempt_id, Reservation.known, Reservation.needs_refresh)
                                     .where(Reservation.period_id == period_id).limit(limit + 1)).all()
            if len(stored) > limit:
                raise ValueError("Allocation exceeds the query limit.")
            return (
                not period.blocked and all(not pending and attributed.get(identity, ZERO) == amount
                                           for identity, amount, pending in stored)
                and all((sum_known_amounts(parts.values()) or ZERO) == known
                        for parts in (totals.by_provider, totals.by_reported_model, totals.by_purpose))
                and known == period.spent
            )


def inspect_unattributed(
    sessions: sessionmaker[Session], request_id: UUID, *, limit: int = 100,
) -> Allocation:
    """Internal ledger operator lookup for attempts with no durable ownership link."""
    with get_db_session(sessions) as session:
        return _summary(_read(session, scope=None, request_id=request_id, limit=limit))
