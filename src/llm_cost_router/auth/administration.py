"""Tenant-authorized administration over existing financial and learning authorities."""

from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import aliased

from llm_cost_router.auth.identity import RequestPrincipal
from llm_cost_router.auth.audit import Event, MutationAudit, append
from llm_cost_router.auth.ownership import LedgerAuthority
from llm_cost_router.auth.permissions import AccessDenied, OwnedResourceUnavailable, Permission as P
from llm_cost_router.auth.runtime import TenantRuntime
from llm_cost_router.budget.allocation import Allocation, _row, _summary
from llm_cost_router.core.exceptions import ValidationAppError
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.cost.money import ZERO, sum_known_amounts
from llm_cost_router.cost.reconciliation import AggregateCharge, Evidence, apply_correction
from llm_cost_router.database.budget_models import Budget, BudgetPeriod, Reservation
from llm_cost_router.database.identity_models import RequestOwner
from llm_cost_router.database.ledger_models import AccountingRequest, ProviderCall, QualityAuditRecord, ReconciliationRecord
from llm_cost_router.database.session import get_db_session
from llm_cost_router.learning.experiments import Experiment, ExperimentStore
from llm_cost_router.learning.feedback import Feedback, FeedbackDenied, Reviewer
from llm_cost_router.learning.history import Window, cohort_metrics, read_history
from llm_cost_router.learning.registry import Bundle, EvaluationEvidence, Operator, PolicyRegistry, Reason
from llm_cost_router.learning.runtime import AdaptiveRuntime, outcomes


class TenantAllocation(Allocation):
    by_project: dict[str, Decimal]
    by_principal: dict[str, Decimal]
    by_credential: dict[str, Decimal]
    by_period: dict[str, Decimal]


class TenantAdmin:
    def __init__(self, runtime: TenantRuntime, actor: RequestPrincipal) -> None:
        self.runtime, self.actor = runtime, actor
        self.identity = runtime.identity

    def _check(self, permission: P, *, project: bool = True) -> RequestPrincipal:
        if project and self.actor.project is None:
            raise AccessDenied()
        return self.identity.check(self.actor, permission)

    def _owner(self, session, identity: UUID, actor: RequestPrincipal, *, own=False) -> RequestOwner:
        query = select(RequestOwner).where(RequestOwner.request_id == identity, RequestOwner.organization_id == actor.organization,
                                           RequestOwner.project_id == actor.project)
        if own:
            query = query.where(RequestOwner.principal_id == actor.principal)
        row = session.scalar(query)
        if row is None:
            raise OwnedResourceUnavailable()
        return row

    def _mutation(self, permission: P, event: Event, *, request: UUID | None = None) -> MutationAudit | None:
        if self.runtime.audit is None:
            return None

        def record(session, target: UUID) -> None:
            verified = self.identity.current(session, self.actor, permission)
            append(session, event, "completed", actor=verified, target=target, request=request)

        return record

    def audit_events(self, **page):
        if self.runtime.audit is None:
            raise OwnedResourceUnavailable()
        return self.runtime.audit.inspect(self.identity, self.actor, **page)

    def usage(self, *, limit: int = 500, start: datetime | None = None, end: datetime | None = None) -> TenantAllocation:
        actor = self._check(P.USAGE, project=False)
        if actor.project is None and actor.organization_role not in ("administrator", "owner"):
            raise AccessDenied()
        if not 1 <= limit <= 1000 or any(value is not None and value.utcoffset() is None for value in (start, end)):
            raise ValidationAppError("Usage requires a bounded query and timezone-aware dates.")
        if start is not None and end is not None and start >= end:
            raise ValidationAppError("The requested window is invalid.")
        correction = aliased(ReconciliationRecord)
        with get_db_session(self.identity.sessions) as session:
            query = select(AccountingRequest, ProviderCall, Reservation, correction, RequestOwner).join(
                RequestOwner, RequestOwner.request_id == AccountingRequest.id,
            ).join(ProviderCall, ProviderCall.request_id == AccountingRequest.id).outerjoin(
                Reservation, (Reservation.request_id == ProviderCall.request_id) & (Reservation.attempt_id == ProviderCall.id),
            ).outerjoin(correction, (correction.attempt_id == ProviderCall.id) & (correction.slot == "accounting")).where(
                RequestOwner.organization_id == actor.organization, ProviderCall.dispatched_at.is_not(None),
            )
            if actor.project is not None:
                query = query.where(RequestOwner.project_id == actor.project)
            if start is not None:
                query = query.where(AccountingRequest.created_at >= start)
            if end is not None:
                query = query.where(AccountingRequest.created_at < end)
            calls = session.execute(query.order_by(ProviderCall.created_at, ProviderCall.id).limit(limit + 1)).all()
            if len(calls) > limit:
                raise ValidationAppError("Narrow the usage query.")
            from llm_cost_router.auth.identity import project_scope
            rows = tuple(_row(parent, call, reservation, fix, project_scope(owner.project_id))
                         for parent, call, reservation, fix, owner in calls)
            groups: dict[str, dict[str, list[Decimal]]] = {name: {} for name in ("project", "principal", "credential", "period")}
            for row, (*_, owner) in zip(rows, calls, strict=True):
                if row.known_usd is None:
                    continue
                for name, value in (("project", owner.project_id), ("principal", owner.principal_id),
                                    ("credential", owner.credential_id), ("period", row.period)):
                    groups[name].setdefault(str(value) if value is not None else "[unassigned]", []).append(row.known_usd)
            breakdown = {f"by_{name}": {k: sum_known_amounts(v) or ZERO for k, v in group.items()}
                         for name, group in groups.items()}
            return TenantAllocation.model_validate({**_summary(rows).model_dump(), **breakdown})

    def request(self, identity: UUID) -> dict[str, object]:
        allowed = P.USAGE if P.USAGE in self.actor.permissions else P.OWN_REQUEST
        actor = self._check(allowed)
        with get_db_session(self.identity.sessions) as session:
            owner = self._owner(session, identity, actor, own=allowed == P.OWN_REQUEST)
            rows = session.scalars(select(ProviderCall).where(ProviderCall.request_id == identity)
                                   .order_by(ProviderCall.sequence).limit(1001)).all()
            if len(rows) > 1000:
                raise ValidationAppError("Request exceeds the inspection bound.")
            return {"id": identity, "principal": owner.principal_id, "credential": owner.credential_id,
                    "attempts": [{"id": row.id, "provider": row.provider, "model": row.requested_model, "purpose": row.purpose,
                                  "status": row.status} for row in rows]}

    def quality(self, identity: UUID) -> tuple[dict, ...]:
        actor = self._check(P.QUALITY)
        with get_db_session(self.identity.sessions) as session:
            self._owner(session, identity, actor)
            return tuple(row.payload for row in session.scalars(select(QualityAuditRecord).where(
                QualityAuditRecord.request_id == identity).order_by(QualityAuditRecord.created_at).limit(20)))

    def feedback(self, item: Feedback):
        actor = self._check(P.FEEDBACK)
        with get_db_session(self.identity.sessions) as session:
            self._owner(session, item.request, actor, own=True)
        store = self.runtime.services(actor).learning
        reviewer = Reviewer(scope=store.scope, pseudonym=actor.principal.hex, source="user")
        try:
            return store.submit(reviewer, item)
        except FeedbackDenied:
            raise OwnedResourceUnavailable() from None

    def feedback_history(self, identity: UUID):
        actor = self._check(P.FEEDBACK_READ)
        with get_db_session(self.identity.sessions) as session:
            self._owner(session, identity, actor)
        return self.runtime.services(actor).learning.feedback(identity)

    def history(self, window: Window) -> dict[str, object]:
        actor = self._check(P.LEARNING)
        return cohort_metrics(read_history(self.runtime.services(actor).learning, window))

    def create_budget(self, *, label: str) -> UUID:
        actor = self._check(P.BUDGET_MANAGE)
        return self.runtime.budgets(actor.scope).create(policy=label, audit=self._mutation(P.BUDGET_MANAGE, Event.BUDGET_CREATED))

    def add_budget_period(self, start: datetime, end: datetime, capacity: Decimal) -> UUID:
        actor = self._check(P.BUDGET_MANAGE)
        return self.runtime.budgets(actor.scope).add_period(
            start, end, capacity, audit=self._mutation(P.BUDGET_MANAGE, Event.BUDGET_PERIOD),
        )

    def revise_budget(self, period: UUID, capacity: Decimal, revision: int) -> int:
        actor = self._check(P.BUDGET_MANAGE)
        return self.runtime.budgets(actor.scope).revise(
            period, capacity=capacity, revision=revision, audit=self._mutation(P.BUDGET_MANAGE, Event.BUDGET_REVISED),
        )

    def budget(self, period: UUID):
        actor = self._check(P.BUDGET_READ)
        return self.runtime.budgets(actor.scope).inspect(period)

    def budget_periods(self, limit: int = 50) -> tuple[UUID, ...]:
        actor = self._check(P.BUDGET_READ)
        if not 1 <= limit <= 200:
            raise ValueError("A bounded period query is required.")
        with get_db_session(self.identity.sessions) as session:
            return tuple(session.scalars(select(BudgetPeriod.id).join(Budget, Budget.id == BudgetPeriod.budget_id)
                                         .where(Budget.scope == actor.scope).order_by(BudgetPeriod.starts_at.desc()).limit(limit)))

    def warnings(self, period: UUID):
        actor = self._check(P.BUDGET_READ)
        return self.runtime.budgets(actor.scope).warnings(period, repair=False)

    def reconcile(self, evidence: Evidence) -> UUID:
        actor = self._check(P.RECONCILE)
        if isinstance(evidence, AggregateCharge):
            raise AccessDenied()
        with get_db_session(self.identity.sessions) as session:
            owner = self._owner(session, evidence.accounting_id, actor)
            authority = LedgerAuthority(self.identity, worker_request=owner.request_id, worker_org=owner.organization_id,
                                        worker_project=owner.project_id)
        ledger = ProviderCallLedger(self.identity.sessions, budgets=self.runtime.budgets(actor.scope), tenant=authority)
        # Reconciliation deduplication predates tenants. Keep its existing
        # uniqueness semantics inside a collision-resistant project namespace.
        source = "tenant-" + sha256(f"{actor.scope}/{evidence.source}".encode()).hexdigest()[:48]
        return apply_correction(
            ledger, evidence.model_copy(update={"source": source}), approved_by=actor.principal.hex,
            audit=self._mutation(P.RECONCILE, Event.BUDGET_RECONCILED, request=evidence.accounting_id),
        )

    def _policy(self, permission: P) -> tuple[PolicyRegistry, Operator]:
        actor = self._check(permission)
        registry = self.runtime.services(actor).registry
        if registry is None:
            raise AccessDenied()
        return registry, Operator(scope=registry.scope, identity=actor.principal.hex)

    def register_policy(self, bundle: Bundle, *, parent: UUID | None = None) -> UUID:
        registry, operator = self._policy(P.POLICY_REGISTER)
        return registry.register(operator, bundle, parent=parent, audit=self._mutation(P.POLICY_REGISTER, Event.POLICY_REGISTERED))

    def read_policy(self, version: UUID) -> Bundle:
        registry, _ = self._policy(P.POLICY_READ)
        return registry.inspect(version)

    def policy_history(self):
        registry, _ = self._policy(P.POLICY_READ)
        return registry.history()

    def approve_policy(self, version: UUID, evidence: EvaluationEvidence, artifact: bytes, *, reason: Reason) -> None:
        registry, operator = self._policy(P.POLICY_APPROVE)
        registry.approve(operator, version, evidence, artifact, reason=reason,
                         audit=self._mutation(P.POLICY_APPROVE, Event.POLICY_APPROVED))

    def activate_policy(self, version: UUID, revision: int, *, reason: Reason):
        registry, operator = self._policy(P.POLICY_ACTIVATE)
        return registry.transition(operator, version, expected_revision=revision, reason=reason,
                                   audit=self._mutation(P.POLICY_ACTIVATE, Event.POLICY_ACTIVATED))

    def rollback_policy(self, version: UUID, revision: int, *, reason: Reason):
        registry, operator = self._policy(P.POLICY_ROLLBACK)
        return registry.transition(operator, version, expected_revision=revision, reason=reason, action="rollback",
                                   audit=self._mutation(P.POLICY_ROLLBACK, Event.POLICY_ROLLED_BACK))

    def register_experiment(self, definition: Experiment) -> None:
        registry, operator = self._policy(P.EXPERIMENT_MANAGE)
        ExperimentStore(registry).register(operator, definition,
                                           audit=self._mutation(P.EXPERIMENT_MANAGE, Event.EXPERIMENT_REGISTERED))

    def start_experiment(self, experiment: UUID) -> None:
        registry, operator = self._policy(P.EXPERIMENT_MANAGE)
        ExperimentStore(registry).start(operator, experiment, audit=self._mutation(P.EXPERIMENT_MANAGE, Event.EXPERIMENT_STARTED))

    def stop_experiment(self, experiment: UUID) -> None:
        registry, operator = self._policy(P.EXPERIMENT_MANAGE)
        ExperimentStore(registry).stop(operator, experiment, audit=self._mutation(P.EXPERIMENT_MANAGE, Event.EXPERIMENT_STOPPED))

    def experiment(self, identity: UUID, window: Window):
        actor = self._check(P.EXPERIMENT_READ)
        scoped = self.runtime.services(actor)
        if scoped.registry is None:
            raise AccessDenied()
        store = ExperimentStore(scoped.registry)
        store.inspect(identity)
        return outcomes(AdaptiveRuntime(scoped.registry, scoped.learning), identity, window)
