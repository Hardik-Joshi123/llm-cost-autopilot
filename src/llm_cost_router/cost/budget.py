"""Transactional financial capacity for one operator-owned deployment scope."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
import re
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from llm_cost_router.auth.ownership import require_project_scope

from llm_cost_router.budget.policy import BudgetPolicy, load_policy, loopback_ollama, public_denial
from llm_cost_router.budget.warnings import Cause, observe
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError, ReservationProposal
from llm_cost_router.cost.budget_proposal import proposal_for
from llm_cost_router.cost.estimation import CostEstimate
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.cost.money import ZERO, sum_known_amounts
from llm_cost_router.database.budget_models import Budget, BudgetPeriod, Reservation
from llm_cost_router.database.budget_policy_models import BudgetRoutingRecord, BudgetWarningEvent, BudgetWarningState
from llm_cost_router.database.ledger_models import ProviderCall, ReconciliationRecord
from llm_cost_router.database.session import get_db_session
from llm_cost_router.auth.audit import MutationAudit
from llm_cost_router.providers.interface import ProviderRequest
from llm_cost_router.observability.telemetry import observed

if TYPE_CHECKING:
    from llm_cost_router.settings import Settings

_IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}\Z")
_EXPOSURE_STATES = ("dispatched", "unresolved")


def trusted_scope(value: str | None) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError("A valid operator-controlled deployment scope is required.")
    return value


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("Budget boundaries and events require a timezone.")
    return value.astimezone(UTC)


def _amount(value: Decimal) -> Decimal:
    if (not isinstance(value, Decimal) or not value.is_finite() or value < 0
            or (value and (value.adjusted() > 24 or int(value.as_tuple().exponent) < -120))):
        raise ValueError("Capacity requires a supported nonnegative exact Decimal.")
    return value


def _sum(*values: Decimal) -> Decimal:
    return sum_known_amounts(values) or ZERO


@dataclass(frozen=True)
class Balance:
    capacity: Decimal
    spent: Decimal
    held: Decimal
    exposed: Decimal
    blocked: bool

    @property
    def raw_available(self) -> Decimal:
        return _sum(self.capacity, self.spent.copy_negate(), self.held.copy_negate())

    @property
    def available(self) -> Decimal:
        return ZERO if self.blocked else max(ZERO, self.raw_available)

    @property
    def commitment_overrun(self) -> Decimal:
        return max(ZERO, self.raw_available.copy_negate())

    @property
    def actual_overrun(self) -> Decimal:
        return max(ZERO, _sum(self.spent, self.capacity.copy_negate()))


def _balance(period: BudgetPeriod) -> Balance:
    return Balance(period.capacity, period.spent, period.held, period.exposed, period.blocked)


def _lock_period(session: Session, period_id: UUID) -> BudgetPeriod:
    # The first write locks the row on PostgreSQL and takes a write transaction
    # on SQLite. Load the current committed values after obtaining that lock.
    locked = session.scalar(update(BudgetPeriod).where(BudgetPeriod.id == period_id)
                            .values(revision=BudgetPeriod.revision).returning(BudgetPeriod.id))
    period = session.get(BudgetPeriod, locked, populate_existing=True) if locked is not None else None
    if period is None:
        raise BudgetAdmissionError("period_unavailable")
    return period


def check_schema(sessions: sessionmaker[Session]) -> None:
    with get_db_session(sessions) as session:
        for table in (Budget, BudgetPeriod, Reservation):
            session.execute(select(table).limit(0))


def configured_budgets(sessions: sessionmaker[Session], cfg: "Settings") -> "Budgets | None":
    if cfg.budget_mode == "off":
        if cfg.budget_policy_file is not None:
            raise ValueError("A budget policy requires guarded accounting.")
        return None
    if (not cfg.provider_ledger_enabled
            or cfg.background_job_mode == "durable" and cfg.job_idempotency_mode != "guarded"):
        raise ValueError("Guarded budgets require strict accounting and guarded durable workers.")
    scope = trusted_scope(cfg.budget_scope)
    check_schema(sessions)
    policy = load_policy(cfg.budget_policy_file) if cfg.budget_policy_file is not None else None
    if policy is not None:
        if policy.scope != scope or policy.financial_routing and cfg.routing_mode != "intelligent":
            raise ValueError("The financial policy does not match the configured scope or routing mode.")
        with get_db_session(sessions) as session:
            for table in (BudgetRoutingRecord, BudgetWarningEvent, BudgetWarningState):
                session.execute(select(table).limit(0))
    return Budgets(sessions, scope, policy=policy, local_loopback=loopback_ollama(cfg.ollama_base_url))


class Budgets:
    """Trusted internal repository. No request-supplied scope or public API."""

    def __init__(
        self, sessions: sessionmaker[Session], scope: str, *, clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        policy: BudgetPolicy | None = None, local_loopback: bool = False,
    ) -> None:
        self.sessions, self.scope, self.clock = sessions, trusted_scope(scope), clock
        if policy is not None and policy.scope != scope:
            raise ValueError("The financial policy does not match the configured scope.")
        self.policy, self.local_loopback = policy, local_loopback

    def denial(self, reason: str) -> BudgetAdmissionError:
        return public_denial(reason) if self.policy else BudgetAdmissionError(reason)

    def proposal(self, estimate: CostEstimate | None, request: ProviderRequest | None) -> ReservationProposal:
        try:
            quote = proposal_for(estimate, request)
        except BudgetAdmissionError as error:
            reason = error.reason
            if self.policy and estimate and estimate.price.record is None and estimate.status != "local_no_api_charge":
                reason = "price_unavailable"
            raise self.denial(reason) from None
        return quote

    @property
    def hard_fingerprint(self) -> str | None:
        return self.policy.hard.fingerprint if self.policy else None

    def _unresolved(self, session: Session, budget: UUID) -> bool:
        return session.scalar(select(Reservation.id).join(BudgetPeriod).where(
            BudgetPeriod.budget_id == budget, Reservation.state.in_(_EXPOSURE_STATES),
        ).limit(1)) is not None

    def policy_reason(self, proposal: ReservationProposal, unresolved: bool) -> str | None:
        if self.policy:
            hard = self.policy.hard
            local = hard.known_local_zero(proposal, self.local_loopback)
            if (hard.guarantee == "proven_api_charge_bound" or proposal.method == "local_api_zero") and not local:
                return "charge_bound_unavailable"
            if hard.unknown_exposure == "block_chargeable" and unresolved and not local:
                return "unresolved_exposure"
        return None

    def _policy_guard(self, session: Session, budget: UUID, proposal: ReservationProposal) -> None:
        if self.policy is None:
            return
        unresolved = self.policy.hard.unknown_exposure == "block_chargeable" and self._unresolved(session, budget)
        if reason := self.policy_reason(proposal, unresolved):
            raise self.denial(reason)

    def _lock_budget(self, session: Session) -> UUID:
        identity = session.scalar(update(Budget).where(Budget.scope == self.scope).values(policy=Budget.policy)
                                  .returning(Budget.id))
        if identity is None:
            raise self.denial("budget_unavailable")
        return identity

    def create(self, *, policy: str, currency: str = "USD", audit: MutationAudit | None = None) -> UUID:
        if currency != "USD":
            raise ValueError("Only USD budgets are supported.")
        identity = uuid4()
        with get_db_session(self.sessions) as session:
            session.add(Budget(id=identity, scope_type="deployment", scope=self.scope, currency=currency,
                               policy=trusted_scope(policy), created_at=_utc(self.clock())))
            if audit is not None:
                audit(session, identity)
        return identity

    def add_period(self, starts_at: datetime, ends_at: datetime, capacity: Decimal, *, audit: MutationAudit | None = None) -> UUID:
        start, end = _utc(starts_at), _utc(ends_at)
        if start >= end:
            raise ValueError("A budget period must be nonempty.")
        identity, limit = uuid4(), _amount(capacity)
        with get_db_session(self.sessions) as session:
            budget = self._lock_budget(session)
            if session.scalar(select(BudgetPeriod.id).where(
                BudgetPeriod.budget_id == budget, BudgetPeriod.starts_at < end, BudgetPeriod.ends_at > start,
            ).limit(1)) is not None:
                raise ValueError("Budget periods cannot overlap.")
            now = _utc(self.clock())
            period = BudgetPeriod(
                id=identity, budget_id=budget, starts_at=start, ends_at=end, capacity=limit,
                spent=ZERO, held=ZERO, exposed=ZERO, closed=False, blocked=False, revision=1,
                created_at=now, updated_at=now,
            )
            session.add(period)
            if self.policy and self.policy.warnings:
                session.flush()
                observe(session, period, self.policy.warnings, "period_initialized", now)
            if audit is not None:
                audit(session, identity)
        return identity

    def _authorized_period(self, session: Session, period_id: UUID) -> BudgetPeriod:
        if session.scalar(select(BudgetPeriod.id).join(Budget).where(
            Budget.scope == self.scope, BudgetPeriod.id == period_id,
        )) is None:
            raise BudgetAdmissionError("period_unavailable")
        return _lock_period(session, period_id)

    def revise(self, period_id: UUID, *, capacity: Decimal, revision: int, close: bool = False,
               audit: MutationAudit | None = None) -> int:
        limit = _amount(capacity)
        with get_db_session(self.sessions) as session:
            period = self._authorized_period(session, period_id)
            if period.closed or revision != period.revision:
                raise BudgetAdmissionError("period_revision_conflict")
            # Preserve an explicit overcommit if the operator reduces capacity.
            period.capacity, period.closed = limit, close
            period.revision += 1
            period.updated_at = _utc(self.clock())
            session.flush()
            observe(session, period, self.policy.warnings if self.policy else None, "capacity_changed", period.updated_at)
            if audit is not None:
                audit(session, period_id)
            return period.revision

    @observed("finance.reserve", lambda _: "accepted")
    def reserve(self, session: Session, call: ProviderCall, proposal: ReservationProposal) -> UUID:
        require_project_scope(session, call.request_id, self.scope)
        budget = self._lock_budget(session)
        if call.status != "prepared" or (call.provider, call.requested_model) != (proposal.provider, proposal.model):
            raise BudgetAdmissionError("reservation_identity_conflict")
        existing = _reservation(session, call.id)
        if existing is not None:
            period = session.get(BudgetPeriod, existing.period_id)
            if (period is None or period.budget_id != budget or existing.request_id != call.request_id
                    or ReservationProposal.model_validate(existing.proposal) != proposal or existing.state != "reserved"):
                raise BudgetAdmissionError("reservation_identity_conflict")
            return existing.id
        try:
            period = self._current(session, budget, _utc(self.clock()))
        except BudgetAdmissionError as error:
            raise self.denial(error.reason) from None
        when = _utc(self.clock())
        # Recheck wall time and closure after waiting behind a settlement or change.
        start = period.starts_at.replace(tzinfo=UTC) if period.starts_at.tzinfo is None else period.starts_at
        end = period.ends_at.replace(tzinfo=UTC) if period.ends_at.tzinfo is None else period.ends_at
        if period.closed or not start <= when < end:
            raise self.denial("period_unavailable")
        if period.blocked:
            raise self.denial("period_reconciliation_required")
        self._policy_guard(session, budget, proposal)
        if proposal.amount > _balance(period).raw_available:
            raise self.denial("capacity_unavailable")
        identity = uuid4()
        session.add(Reservation(
            id=identity, period_id=period.id, request_id=call.request_id, attempt_id=call.id,
            amount=proposal.amount, known=ZERO, remaining=proposal.amount, proposal=proposal.model_dump(mode="json"),
            state="reserved", reason="capacity_authorized", needs_refresh=False, created_at=when, updated_at=when,
        ))
        period.held = _sum(period.held, proposal.amount)
        period.updated_at = when
        session.flush()
        if self.policy is not None:
            observe(session, period, self.policy.warnings, "reserved", when)
        return identity

    @staticmethod
    def _current(session: Session, budget: UUID, when: datetime) -> BudgetPeriod:
        ids = session.scalars(select(BudgetPeriod.id).where(
            BudgetPeriod.budget_id == budget, BudgetPeriod.starts_at <= when, BudgetPeriod.ends_at > when,
            BudgetPeriod.closed.is_(False),
        ).limit(2)).all()
        if len(ids) != 1:
            raise BudgetAdmissionError("period_unavailable")
        return _lock_period(session, ids[0])

    def current(self, *, at: datetime | None = None) -> tuple[UUID, Balance]:
        with get_db_session(self.sessions) as session:
            period = self._current(session, self._lock_budget(session), _utc(at or self.clock()))
            return period.id, _balance(period)

    def dispatch(self, session: Session, attempt_id: UUID, when: datetime) -> None:
        # With a scope-wide unknown-exposure rule, serialize authorization
        # across period rollover using the same scope -> period lock order.
        budget = self._lock_budget(session) if self.policy else None
        row = _reservation(session, attempt_id)
        if row is None or row.state != "reserved":
            raise BudgetAdmissionError("reservation_unavailable")
        require_project_scope(session, row.request_id, self.scope)
        period = self._authorized_period(session, row.period_id)
        if self.policy:
            now = _utc(self.clock())
            starts = period.starts_at if period.starts_at.tzinfo else period.starts_at.replace(tzinfo=UTC)
            ends = period.ends_at if period.ends_at.tzinfo else period.ends_at.replace(tzinfo=UTC)
            if period.closed or not starts <= now < ends:
                raise self.denial("period_unavailable")
        if period.blocked:
            raise self.denial("period_reconciliation_required" if self.policy else "capacity_unavailable")
        if _balance(period).raw_available < ZERO:
            raise self.denial("capacity_unavailable")
        if budget is not None:
            self._policy_guard(session, budget, ReservationProposal.model_validate(row.proposal))
        row.dispatched_at = _utc(when)
        _project(period, row, "dispatched", "dispatch_authorized", ZERO, row.amount, None, _utc(when))

    def warnings(self, period_id: UUID, *, limit: int = 100, repair: bool = False) -> tuple[tuple[BudgetWarningEvent, ...], int]:
        if not 1 <= limit <= 500:
            raise ValueError("Warning inspection requires a bounded limit.")
        with get_db_session(self.sessions) as session:
            period = self._authorized_period(session, period_id)
            if repair:
                observe(session, period, self.policy.warnings if self.policy else None, "repair", _utc(self.clock()))
            state = session.get(BudgetWarningState, period_id)
            rows = session.scalars(select(BudgetWarningEvent).where(BudgetWarningEvent.period_id == period_id)
                                   .order_by(BudgetWarningEvent.created_at, BudgetWarningEvent.id).limit(limit)).all()
            return tuple(rows), len(state.pending) if state else 0

    def inspect(
        self, period_id: UUID, *, limit: int = 100, unresolved_only: bool = False,
    ) -> tuple[Balance, tuple[Reservation, ...]]:
        if not 1 <= limit <= 500:
            raise ValueError("Inspection must use a bounded limit.")
        with get_db_session(self.sessions) as session:
            period = self._authorized_period(session, period_id)
            query = select(Reservation).where(Reservation.period_id == period_id)
            if unresolved_only:
                query = query.where(Reservation.state.in_(_EXPOSURE_STATES) | Reservation.needs_refresh.is_(True))
            rows = session.scalars(query.order_by(Reservation.created_at, Reservation.id).limit(limit)).all()
            return _balance(period), tuple(rows)

    def verify_balance(self, period_id: UUID, *, scan_limit: int = 5000) -> bool:
        if not 1 <= scan_limit <= 10000:
            raise ValueError("Verification must use a bounded scan.")
        with get_db_session(self.sessions) as session:
            period = self._authorized_period(session, period_id)
            rows = session.execute(select(Reservation, ProviderCall, ReconciliationRecord).join(
                ProviderCall, ProviderCall.id == Reservation.attempt_id,
            ).outerjoin(ReconciliationRecord, (ReconciliationRecord.attempt_id == ProviderCall.id)
                        & (ReconciliationRecord.slot == "accounting")).where(
                Reservation.period_id == period_id,
            ).limit(scan_limit + 1)).all()
            if len(rows) > scan_limit:
                raise ValueError("The period exceeds the verification scan limit.")
            if any(row.needs_refresh or _target(row, call, adjustment) != (
                row.state, row.reason, row.known, row.remaining, row.correction_id,
            ) for row, call, adjustment in rows):
                return False
            return (period.spent, period.held, period.exposed, period.blocked) == (
                _sum(*(row.known for row, _, _ in rows)), _sum(*(row.remaining for row, _, _ in rows)),
                _sum(*(row.remaining for row, _, _ in rows if row.state in _EXPOSURE_STATES)), False,
            )

    def reconcile(self, attempt_id: UUID) -> bool:
        """Rebuild one projection from recorded evidence. No provider execution."""
        # Import here to reuse the ledger's lock order without a module cycle.
        from llm_cost_router.cost.ledger import lock_attempt, lock_request

        with get_db_session(self.sessions) as session:
            request = session.scalar(select(ProviderCall.request_id).where(ProviderCall.id == attempt_id))
            if request is None:
                return False
            require_project_scope(session, request, self.scope)
            lock_request(session, request)
            lock_attempt(session, attempt_id)
            row = _reservation(session, attempt_id)
            if row is None:
                return False
            self._authorized_period(session, row.period_id)
            restored = sync_reservation(session, attempt_id, _utc(self.clock()), self)
        if not restored:
            raise BudgetAdmissionError("period_reconciliation_required")
        return True


def _reservation(session: Session, attempt_id: UUID) -> Reservation | None:
    return session.scalar(select(Reservation).where(Reservation.attempt_id == attempt_id))


def _project(
    period: BudgetPeriod, row: Reservation, state: str, reason: str, known: Decimal, remaining: Decimal,
    correction: UUID | None, when: datetime,
) -> None:
    if (row.state, row.reason, row.known, row.remaining, row.correction_id) == (state, reason, known, remaining, correction):
        return
    previous_exposure = row.remaining if row.state in _EXPOSURE_STATES else ZERO
    exposure = remaining if state in _EXPOSURE_STATES else ZERO
    period.spent = _sum(period.spent, row.known.copy_negate(), known)
    period.held = _sum(period.held, row.remaining.copy_negate(), remaining)
    period.exposed = _sum(period.exposed, previous_exposure.copy_negate(), exposure)
    period.updated_at = when
    row.state, row.reason, row.known, row.remaining, row.correction_id = state, reason, known, remaining, correction
    row.updated_at = when
    if state == "settled" and row.settled_at is None:
        row.settled_at = when
    elif state == "released" and row.released_at is None:
        row.released_at = when


def _target(
    row: Reservation, call: ProviderCall, adjustment: ReconciliationRecord | None,
) -> tuple[str, str, Decimal, Decimal, UUID | None]:
    correction = adjustment.id if adjustment else None
    if call.dispatched_at is None and (call.status == "not_dispatched" or adjustment is not None
                                       and adjustment.supplied.get("kind") == "confirm_not_dispatched"):
        return "released", "no_dispatch_evidence", ZERO, ZERO, correction
    payload = adjustment.effective if adjustment is not None and adjustment.effective is not None else call.evidence
    if payload is None:
        if call.dispatched_at is None:
            return "reserved", "capacity_authorized", ZERO, row.amount, correction
        return "dispatched", "dispatch_authorized", ZERO, row.amount, correction
    evidence = AttemptEvidence.model_validate(payload)
    # Only supported USD token costs are spent. Separate unresolved costs
    # retain coverage; confirmed local infrastructure cost lies outside this budget.
    other_exposure = set(evidence.separate_charges) - {"infrastructure_cost_unobserved"}
    if evidence.total is not None and evidence.currency == "USD" and not other_exposure:
        return "settled", "ledger_charge_calculated", evidence.total, ZERO, correction
    known = (evidence.subtotal or evidence.total or ZERO) if evidence.currency == "USD" else ZERO
    return "unresolved", "charge_unconfirmed", known, max(ZERO, _sum(row.amount, known.copy_negate())), correction


def sync_reservation(session: Session, attempt_id: UUID, when: datetime, budgets: Budgets | None = None) -> bool:
    """Project durable ledger evidence while preserving it if projection fails."""
    row = _reservation(session, attempt_id)
    if row is None:
        return True
    if budgets is not None:
        require_project_scope(session, row.request_id, budgets.scope)
        budgets._authorized_period(session, row.period_id)
    period = _lock_period(session, row.period_id)
    call = session.get(ProviderCall, attempt_id, populate_existing=True)
    assert call is not None
    adjustment = session.scalar(select(ReconciliationRecord).where(
        ReconciliationRecord.attempt_id == attempt_id, ReconciliationRecord.slot == "accounting",
    ))
    warnings = budgets.policy.warnings if budgets and budgets.policy else None
    previous = (row.state, row.known, row.remaining, row.correction_id, period.blocked)
    try:
        with session.begin_nested():
            state, reason, known, remaining, correction = _target(row, call, adjustment)
            _project(period, row, state, reason, known, remaining, correction, when)
            if row.needs_refresh:
                row.needs_refresh = False
                session.flush()
                period.blocked = session.scalar(select(Reservation.id).where(
                    Reservation.period_id == period.id, Reservation.needs_refresh.is_(True),
                ).limit(1)) is not None
            session.flush()
    except (SQLAlchemyError, ValueError, ArithmeticError):
        # Commit the ledger evidence and freeze new authorization in this
        # period until the projection is reconciled from the stored evidence.
        row.needs_refresh = True
        period.blocked = True
        session.flush()
        if budgets is None or budgets.policy is not None:
            observe(session, period, warnings, "projection_blocked", when)
        return False
    if (budgets is None or budgets.policy is not None) and previous != (
        row.state, row.known, row.remaining, row.correction_id, period.blocked,
    ):
        cause: Cause = "corrected" if adjustment else "released" if row.state == "released" else "settled"
        observe(session, period, warnings, cause, when)
    return True
