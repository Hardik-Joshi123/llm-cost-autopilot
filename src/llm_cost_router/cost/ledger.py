"""Short SQLAlchemy transactions for the authoritative attempt ledger."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.orm import Session, aliased, sessionmaker
from llm_cost_router.auth.ownership import LedgerAuthority, require_request

from llm_cost_router.cost.budget import sync_reservation
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError, ReservationProposal
from llm_cost_router.cost.ledger_evidence import (
    AttemptEvidence,
    EstimateSnapshot,
    Purpose,
    VerificationState,
    safe_identifier,
)
from llm_cost_router.database.ledger_models import AccountingRequest, ProviderCall, QualityAuditRecord, ReconciliationRecord
from llm_cost_router.database.background_models import FallbackRecord
from llm_cost_router.database.job_guard import active_claim, add_logical_step, verify_owner
from llm_cost_router.database.session import get_db_session

if TYPE_CHECKING:
    from llm_cost_router.cost.budget import Budgets
    from llm_cost_router.router.decision import RoutingDecision


class LedgerConflict(ValueError):
    """The requested accounting transition conflicts with existing evidence."""


def lock_attempt(session: Session, attempt_id: UUID) -> None:
    """Serialize dispatch and reconciliation even on the isolated SQLite runner."""
    identity = session.execute(
        update(ProviderCall).where(ProviderCall.id == attempt_id)
        .values(sequence=ProviderCall.sequence).returning(ProviderCall.id)
    ).scalar_one_or_none()
    if identity is None:
        raise LedgerConflict("Unknown attempt.")


def lock_request(session: Session, request_id: UUID) -> None:
    """Keep attempt receipt membership stable while approving external evidence."""
    requests = AccountingRequest.__table__
    identity = session.execute(
        update(requests).where(requests.c.id == request_id)
        .values(attempt_count=requests.c.attempt_count).returning(requests.c.id)
    ).scalar_one_or_none()
    if identity is None:
        raise LedgerConflict("Unknown accounting request.")


class ProviderCallLedger:
    def __init__(self, sessions: sessionmaker[Session], *, budgets: Budgets | None = None,
                 tenant: LedgerAuthority | None = None) -> None:
        self.sessions, self.budgets = sessions, budgets
        if tenant is not None and (budgets is None or budgets.scope != tenant.scope):
            raise LedgerConflict("Tenant accounting requires its project financial authority.")
        self.tenant = tenant

    def create_request(self, request_id: str, trace_id: str) -> UUID:
        identity = uuid4()
        with get_db_session(self.sessions) as session:
            self.create_in(session, identity, request_id, trace_id, datetime.now(UTC))
        return identity

    def create_in(self, session: Session, identity: UUID, request_id: str, trace_id: str, at: datetime) -> None:
        if not all(safe_identifier(value) and len(value) <= 64 for value in (request_id, trace_id)):
            raise ValueError("Invalid accounting correlation identifier.")
        session.add(AccountingRequest(id=identity, request_id=request_id, trace_id=trace_id, created_at=at))
        if self.tenant is not None:
            session.flush()
            self.tenant.record(session, identity)

    def require_owner(self, session: Session, request_id: UUID, *, execution: bool = False) -> None:
        require_request(session, request_id, self.tenant, execution=execution)

    def prepare_attempt(
        self, request_id: UUID, *, purpose: Purpose, provider: str, requested_model: str,
        estimate: EstimateSnapshot | None = None, predecessor: UUID | None = None,
        decision: RoutingDecision | None = None,
        fallback_id: UUID | None = None,
        reservation: ReservationProposal | None = None,
    ) -> UUID:
        if not safe_identifier(provider) or len(provider) > 32 or not safe_identifier(requested_model):
            raise ValueError("Invalid provider call identity.")
        if (purpose in ("retry", "escalation") or purpose == "fallback" and fallback_id is None) and predecessor is None:
            raise LedgerConflict("The requested attempt requires a predecessor.")
        identity = uuid4()
        with get_db_session(self.sessions) as session:
            self.require_owner(session, request_id, execution=True)
            # Core RETURNING keeps the integer sequence independent of ORM
            # result adaptation for verification updates returning a UUID.
            verify_owner(session, request_id, purpose, predecessor, preparing=True)
            requests = AccountingRequest.__table__
            parent = update(requests).where(requests.c.id == request_id)
            if purpose in ("reference", "judge", "verification", "escalation"):
                parent = parent.where(requests.c.foreground_closed, requests.c.verification == "running")
            else:
                parent = parent.where(requests.c.foreground_closed.is_(False))
                if purpose == "original":
                    parent = parent.where(requests.c.attempt_count == 0)
                elif purpose != "fallback" or fallback_id is None or predecessor is not None:
                    parent = parent.where(requests.c.attempt_count > 0)
            sequence = session.execute(
                parent.values(attempt_count=requests.c.attempt_count + 1).returning(requests.c.attempt_count)
            ).scalar_one_or_none()
            if sequence is None:
                raise LedgerConflict("The request is closed or cannot accept this attempt.")
            fallback = None
            if fallback_id is not None:
                fallback = session.get(FallbackRecord, fallback_id)
                if (
                    purpose != "fallback" or fallback is None or fallback.request_id != request_id
                    or fallback.predecessor_id != predecessor or fallback.attempt_id is not None or fallback.result is not None
                    or (fallback.selected_provider, fallback.selected_model) != (provider, requested_model)
                    or len(fallback.payload["previous"]) != sequence - 1 or sequence > fallback.payload["max_attempts"]
                ):
                    raise LedgerConflict("Fallback differs from its durable authorization.")
            if predecessor is not None:
                previous = session.get(ProviderCall, predecessor)
                if previous is None or previous.request_id != request_id:
                    raise LedgerConflict("The predecessor belongs to a different or unknown request.")
                if purpose == "retry" and (previous.provider, previous.requested_model) != (provider, requested_model):
                    raise LedgerConflict("A retry must target the same deployment as its predecessor.")
            if purpose == "escalation":
                authorization = session.scalar(select(QualityAuditRecord).where(
                    QualityAuditRecord.request_id == request_id, QualityAuditRecord.slot == "authorization",
                ))
                target = (authorization.payload.get("target") or {}).get("identity") if authorization else None
                if (
                    authorization is None or authorization.attempt_id != predecessor or not target
                    or (target.get("provider"), target.get("native_model")) != (provider, requested_model)
                ):
                    raise LedgerConflict("The escalation does not match a durable authorization.")
            call = ProviderCall(
                id=identity, request_id=request_id, sequence=sequence, predecessor_id=predecessor,
                purpose=purpose, provider=provider, requested_model=requested_model, status="prepared",
                created_at=datetime.now(UTC), estimate=estimate.model_dump(mode="json") if estimate else None,
            )
            session.add(call)
            if self.budgets is not None:
                if reservation is None:
                    raise BudgetAdmissionError("estimate_unavailable")
                session.flush()
                self.budgets.reserve(session, call, reservation)
            add_logical_step(session, request_id, purpose, identity)
            if self.budgets is not None and active_claim.get() is not None:
                session.flush()
                verify_owner(session, request_id, purpose, predecessor, preparing=False, attempt_id=identity)
            if fallback is not None:
                session.flush()
                fallback.attempt_id = identity
            if decision is not None:
                from llm_cost_router.database.routing_decisions import persist_decision

                session.flush()
                persist_decision(session, request_id, identity, decision)
                if self.budgets and self.budgets.policy and self.budgets.policy.financial_routing:
                    from llm_cost_router.budget.routing import persist_result

                    if not persist_result(session, decision.id, request_id, attempt_id=identity):
                        raise LedgerConflict("Financial routing evidence is missing.")
        return identity

    def mark_dispatched(self, attempt_id: UUID, at: datetime | None = None) -> None:
        dispatch_at = at or datetime.now(UTC)
        if dispatch_at.utcoffset() is None:
            raise ValueError("Dispatch timestamps require a time zone.")
        with get_db_session(self.sessions) as session:
            attempt = session.get(ProviderCall, attempt_id)
            if attempt is None:
                raise LedgerConflict("Unknown provider attempt.")
            self.require_owner(session, attempt.request_id, execution=True)
            if active_claim.get() is not None:
                verify_owner(session, attempt.request_id, attempt.purpose, attempt.predecessor_id,
                             preparing=False, attempt_id=attempt_id)
            lock_attempt(session, attempt_id)
            correction = session.scalar(select(ReconciliationRecord.id).where(
                ReconciliationRecord.attempt_id == attempt_id, ReconciliationRecord.slot == "accounting",
            ))
            if correction is not None:
                raise LedgerConflict("A reconciled attempt cannot be dispatched.")
            changed = session.execute(
                update(ProviderCall).where(ProviderCall.id == attempt_id, ProviderCall.status == "prepared")
                .values(status="dispatched", dispatched_at=dispatch_at).returning(ProviderCall.id)
            ).scalar_one_or_none()
            if changed is None:
                raise LedgerConflict("Attempt is already dispatched or unavailable.")
            if self.budgets is not None:
                self.budgets.dispatch(session, attempt_id, dispatch_at)
                if active_claim.get() is not None:
                    verify_owner(session, attempt.request_id, attempt.purpose, attempt.predecessor_id,
                                 preparing=False, attempt_id=attempt_id)

    def finalize(self, attempt_id: UUID, evidence: AttemptEvidence) -> bool:
        payload = evidence.model_dump(mode="json")
        eligible = ("prepared", "dispatched") if evidence.status == "not_dispatched" else ("dispatched",)
        with get_db_session(self.sessions) as session:
            request_id = session.scalar(select(ProviderCall.request_id).where(ProviderCall.id == attempt_id))
            if request_id is None:
                raise LedgerConflict("Unknown attempt.")
            self.require_owner(session, request_id)
            lock_request(session, request_id)
            lock_attempt(session, attempt_id)
            adjusted = select(ReconciliationRecord.id).where(
                ReconciliationRecord.attempt_id == attempt_id, ReconciliationRecord.slot == "accounting",
            ).exists()
            changed = session.execute(
                update(ProviderCall).where(ProviderCall.id == attempt_id, ProviderCall.status.in_(eligible), ~adjusted)
                .values(status=evidence.status, finalized_at=datetime.now(UTC), evidence=payload).returning(ProviderCall.id)
            ).scalar_one_or_none()
            if changed is None:
                current = session.get(ProviderCall, attempt_id)
                if (
                    current is None or current.status != evidence.status or current.evidence is None
                    or AttemptEvidence.model_validate(current.evidence) != evidence
                ):
                    raise LedgerConflict("Conflicting terminal attempt evidence.")
            if self.budgets is not None:
                return sync_reservation(session, attempt_id, datetime.now(UTC), self.budgets)
        return True

    def close_foreground(self, request_id: UUID, legacy_row_id: int | None, *, expects_verification: bool) -> None:
        # One update makes verification expectations visible with foreground closure.
        target = "scheduled" if expects_verification else "not_required"
        with get_db_session(self.sessions) as session:
            self.require_owner(session, request_id)
            changed = session.execute(
                update(AccountingRequest).where(AccountingRequest.id == request_id, AccountingRequest.foreground_closed.is_(False))
                .values(foreground_closed=True, verification=target, legacy_row_id=legacy_row_id)
                .returning(AccountingRequest.id)
            ).scalar_one_or_none()
            if changed is None:
                raise LedgerConflict("Foreground accounting is already closed or unknown.")

    def transition_verification(self, request_id: UUID, target: VerificationState) -> None:
        previous = {"running": "scheduled", "completed": "running", "failed": "running"}.get(target)
        if previous is None:
            raise LedgerConflict("Invalid verification transition.")
        with get_db_session(self.sessions) as session:
            self.require_owner(session, request_id)
            changed = session.execute(
                update(AccountingRequest).where(AccountingRequest.id == request_id, AccountingRequest.verification == previous)
                .values(verification=target).returning(AccountingRequest.id)
            ).scalar_one_or_none()
            if changed is None:
                raise LedgerConflict("Concurrent or invalid verification transition.")

    def snapshot(self, request_id: UUID) -> tuple[AccountingRequest, Sequence[ProviderCall]] | None:
        """Read the parent and all attempts in one statement-level snapshot."""
        with get_db_session(self.sessions) as session:
            self.require_owner(session, request_id)
            rows = session.execute(
                select(AccountingRequest, ProviderCall).outerjoin(ProviderCall, ProviderCall.request_id == AccountingRequest.id)
                .where(AccountingRequest.id == request_id).order_by(ProviderCall.sequence)
            ).all()
            if not rows:
                return None
            return rows[0][0], tuple(call for _, call in rows if call is not None)

    def reconciled_snapshot(
        self, request_id: UUID,
    ) -> tuple[AccountingRequest, Sequence[tuple[ProviderCall, ReconciliationRecord | None, ReconciliationRecord | None]]] | None:
        """Read attempts, adjustments and independent billing evidence in one statement."""
        adjustment = aliased(ReconciliationRecord)
        billing = aliased(ReconciliationRecord)
        with get_db_session(self.sessions) as session:
            self.require_owner(session, request_id)
            rows = session.execute(
                select(AccountingRequest, ProviderCall, adjustment, billing)
                .outerjoin(ProviderCall, ProviderCall.request_id == AccountingRequest.id)
                .outerjoin(adjustment, (adjustment.attempt_id == ProviderCall.id) & (adjustment.slot == "accounting"))
                .outerjoin(billing, (billing.attempt_id == ProviderCall.id) & (billing.slot == "billing"))
                .where(AccountingRequest.id == request_id).order_by(ProviderCall.sequence)
            ).all()
            if not rows:
                return None
            return rows[0][0], tuple((call, fix, charge) for _, call, fix, charge in rows if call is not None)
