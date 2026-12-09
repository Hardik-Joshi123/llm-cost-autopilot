"""Bounded, read-only projections for the authenticated console."""

from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel
from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import aliased

from llm_cost_router.api import console_schemas as schema
from llm_cost_router.api.tenant_routes import _admin
from llm_cost_router.auth.identity import RequestPrincipal
from llm_cost_router.auth.permissions import AccessDenied, OwnedResourceUnavailable, Permission as P
from llm_cost_router.budget.allocation import Attribution, _row, _summary
from llm_cost_router.core.exceptions import ValidationAppError
from llm_cost_router.cost.aggregation import summarize_snapshot
from llm_cost_router.cost.budget import _balance
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.database.adaptive_models import AdaptiveDecisionRecord
from llm_cost_router.database.budget_models import Budget, BudgetPeriod, Reservation
from llm_cost_router.database.budget_policy_models import BudgetRoutingRecord
from llm_cost_router.database.identity_models import ApiCredential, Project, ProjectRole, RequestOwner
from llm_cost_router.database.learning_models import LearningRequest
from llm_cost_router.database.ledger_models import AccountingRequest, ProviderCall, ReconciliationRecord, RoutingDecisionRecord
from llm_cost_router.database.session import get_db_session
from llm_cost_router.learning.diagnostics import diagnose, summarize
from llm_cost_router.learning.history import QualityPoint, Window, quality_points, read_history
from llm_cost_router.learning.runtime import DecisionTrace
from llm_cost_router.learning.stats import distribution
from llm_cost_router.models.registry import list_models
from llm_cost_router.router.decision import RoutingDecision

console_router = APIRouter(prefix="/v1")
Limit = Annotated[int, Query(ge=1, le=100)]
WindowPreset = Literal["24h", "7d", "30d"]


class SessionView(BaseModel):
    organization: UUID
    principal: UUID
    project: UUID | None
    bound_project: UUID | None
    permissions: list[P]
    replay_enabled: bool


class ProjectView(BaseModel):
    id: UUID
    name: str


def _private(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"


def _window(window: WindowPreset, start: datetime | None, end: datetime | None) -> tuple[datetime, datetime]:
    now = datetime.now(UTC)
    if start is None and end is None:
        return now - timedelta(days={"24h": 1, "7d": 7, "30d": 30}[window]), now
    if (start is None or end is None or start.utcoffset() is None or end.utcoffset() is None
            or not timedelta(0) < end - start <= timedelta(days=31) or end > now):
        raise ValidationAppError("Provide a UTC date range of at most 31 days.")
    return start.astimezone(UTC), end.astimezone(UTC)


def _aware(value: datetime) -> datetime:
    return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)


def _owned(actor: RequestPrincipal):
    return and_(RequestOwner.organization_id == actor.organization, RequestOwner.project_id == actor.project)


def _money(rows: tuple[Attribution, ...]) -> dict:
    return _summary(rows).model_dump(mode="json", exclude={"attempts"})


@console_router.get("/session")
def session_view(request: Request, response: Response) -> SessionView:
    _private(response)
    admin = _admin(request)
    actor = admin.actor
    with get_db_session(admin.identity.sessions) as session:
        credential = session.get(ApiCredential, actor.credential)
        if credential is None:
            raise OwnedResourceUnavailable()
        return SessionView(
            organization=actor.organization, principal=actor.principal, project=actor.project,
            bound_project=credential.project_id, permissions=sorted(actor.permissions),
            replay_enabled=admin.runtime.cfg.request_idempotency_mode == "trusted_scope",
        )


@console_router.get("/projects")
def projects(request: Request, response: Response, limit: Limit = 100) -> list[ProjectView]:
    _private(response)
    admin = _admin(request)
    actor = admin.actor
    with get_db_session(admin.identity.sessions) as session:
        credential = session.get(ApiCredential, actor.credential)
        if credential is None:
            raise OwnedResourceUnavailable()
        q = select(Project).where(Project.organization_id == actor.organization, Project.active.is_(True))
        q = q.outerjoin(ProjectRole, and_(ProjectRole.project_id == Project.id, ProjectRole.principal_id == actor.principal))
        if credential.project_id is not None:
            q = q.where(Project.id == credential.project_id)
        if actor.organization_role in ("owner", "administrator"):
            q = q.where(or_(ProjectRole.project_id.is_(None), ProjectRole.active.is_(True)))
        else:
            q = q.where(ProjectRole.active.is_(True))
        return [ProjectView(id=row.id, name=row.name)
                for row in session.scalars(q.order_by(Project.name, Project.id).limit(limit))]


@console_router.get("/console/cost", response_model=schema.CostView)
def cost(request: Request, response: Response, window: WindowPreset = "7d",
         start: datetime | None = None, end: datetime | None = None) -> dict[str, object]:
    _private(response)
    admin = _admin(request)
    actor = admin._check(P.USAGE)
    start, end = _window(window, start, end)
    allocation = admin.usage(start=start, end=end, limit=1000)
    with get_db_session(admin.identity.sessions) as session:
        requests = session.scalar(select(func.count(AccountingRequest.id)).join(
            RequestOwner, RequestOwner.request_id == AccountingRequest.id,
        ).where(_owned(actor), AccountingRequest.created_at >= start, AccountingRequest.created_at < end))
    buckets: dict[datetime, list[Attribution]] = defaultdict(list)
    for row in allocation.attempts:
        day = _aware(row.request_created_at).replace(minute=0, second=0, microsecond=0)
        if end - start > timedelta(days=1):
            day = day.replace(hour=0)
        buckets[day].append(row)
    models: dict[tuple[str, str, str | None], list[Attribution]] = defaultdict(list)
    purposes: dict[str, list[Attribution]] = defaultdict(list)
    for row in allocation.attempts:
        models[(row.provider, row.requested_model, row.reported_model)].append(row)
        purposes[row.purpose].append(row)
    return {
        **_money(allocation.attempts), "start": start, "end": end,
        "requests": requests, "attempts": len(allocation.attempts),
        "series": [{"at": at, **_money(tuple(rows))} for at, rows in sorted(buckets.items())],
        "models": [{"provider": provider, "requested": requested, "reported": reported,
                    "attempts": len(rows), **_money(tuple(rows))}
                   for (provider, requested, reported), rows in models.items()],
        "purposes": [{"purpose": purpose, "attempts": len(rows), **_money(tuple(rows))}
                     for purpose, rows in purposes.items()],
    }


@console_router.get("/console/requests", response_model=schema.RequestList)
def requests(request: Request, response: Response, window: WindowPreset = "7d", limit: Limit = 50,
             start: datetime | None = None, end: datetime | None = None,
             before: datetime | None = None, before_id: UUID | None = None,
             provider: Annotated[str | None, Query(min_length=1, max_length=32)] = None,
             model: Annotated[str | None, Query(min_length=1, max_length=160)] = None,
             task: Annotated[str | None, Query(min_length=1, max_length=40)] = None,
             state: Literal["closed", "open", "budget_denied"] | None = None) -> dict[str, object]:
    _private(response)
    admin = _admin(request)
    actor = admin._check(P.USAGE)
    start, end = _window(window, start, end)
    if ((before is None) != (before_id is None) or
            before is not None and (before.utcoffset() is None or not start <= before <= end)):
        raise ValidationAppError("The request cursor is invalid.")
    with get_db_session(admin.identity.sessions) as session:
        q = select(AccountingRequest, LearningRequest).join(
            RequestOwner, RequestOwner.request_id == AccountingRequest.id,
        ).outerjoin(LearningRequest, and_(LearningRequest.request_id == AccountingRequest.id,
                                         LearningRequest.scope == actor.scope)).where(
            _owned(actor), AccountingRequest.created_at >= start, AccountingRequest.created_at < end,
        )
        if before is not None and before_id is not None:
            q = q.where(or_(AccountingRequest.created_at < before,
                            and_(AccountingRequest.created_at == before, AccountingRequest.id < before_id)))
        if provider is not None or model is not None:
            calls = select(ProviderCall.id).where(ProviderCall.request_id == AccountingRequest.id,
                                                 ProviderCall.dispatched_at.is_not(None))
            if provider is not None:
                calls = calls.where(ProviderCall.provider == provider)
            if model is not None:
                calls = calls.where(ProviderCall.requested_model == model)
            q = q.where(calls.exists())
        if task is not None:
            q = q.where(LearningRequest.task == task)
        if state == "budget_denied":
            q = q.where(LearningRequest.financial_denial.is_not(None))
        elif state is not None:
            q = q.where(AccountingRequest.foreground_closed.is_(state == "closed"))
        rows = session.execute(q.order_by(AccountingRequest.created_at.desc(), AccountingRequest.id.desc())
                               .limit(limit + 1)).all()
        return {"items": [{
            "id": row.id, "created_at": _aware(row.created_at), "attempts": row.attempt_count,
            "closed": row.foreground_closed, "verification": row.verification,
            "task": learning.task if learning else None,
            "delivery": learning.delivery if learning else None,
            "financial_denial": learning.financial_denial if learning else None,
        } for row, learning in rows[:limit]], "more": len(rows) > limit}


@console_router.get("/console/request", response_model=schema.RequestDetail)
def request_detail(identity: UUID, request: Request, response: Response) -> dict[str, object]:
    _private(response)
    admin = _admin(request)
    whole_project = P.USAGE in admin.actor.permissions
    actor = admin._check(P.USAGE if whole_project else P.OWN_REQUEST)
    correction = aliased(ReconciliationRecord)
    billing = aliased(ReconciliationRecord)
    with get_db_session(admin.identity.sessions) as session:
        admin._owner(session, identity, actor, own=not whole_project)
        parent = session.get(AccountingRequest, identity)
        if parent is None:
            raise OwnedResourceUnavailable()
        projection = session.get(LearningRequest, identity)
        if projection is not None and projection.scope != actor.scope:
            projection = None
        records = session.execute(select(ProviderCall, Reservation, correction, billing).outerjoin(
            Reservation, (Reservation.request_id == ProviderCall.request_id) & (Reservation.attempt_id == ProviderCall.id),
        ).outerjoin(correction, (correction.attempt_id == ProviderCall.id) & (correction.slot == "accounting"))
            .outerjoin(billing, (billing.attempt_id == ProviderCall.id) & (billing.slot == "billing")).where(
            ProviderCall.request_id == identity,
        ).order_by(ProviderCall.sequence).limit(1001)).all()
        if len(records) > 1000:
            raise ValidationAppError("Request exceeds the inspection bound.")
        attributions = {call.id: _row(parent, call, reserve, fix, actor.scope) for call, reserve, fix, _ in records
                        if call.dispatched_at is not None}
        decision_id = session.scalar(select(RoutingDecisionRecord.id).where(RoutingDecisionRecord.accounting_id == identity))
        financial = summarize_snapshot(identity, (parent, [(call, fix, bill) for call, _, fix, bill in records]))
        return {
            "id": identity, "request_id": parent.request_id, "trace_id": parent.trace_id,
            "decision_id": decision_id, "settlement": financial.model_dump(mode="json"),
            "created_at": _aware(parent.created_at), "closed": parent.foreground_closed,
            "verification": parent.verification, "answer": projection.answer_id if projection else None,
            "delivery": projection.delivery if projection else None,
            "financial_denial": projection.financial_denial if projection else None,
            "financial": _money(tuple(attributions.values())),
            "attempts": [{
                "id": call.id, "sequence": call.sequence, "predecessor": call.predecessor_id, "purpose": call.purpose,
                "provider": call.provider, "requested_model": call.requested_model, "status": call.status,
                "created_at": _aware(call.created_at), "dispatched_at": _aware(call.dispatched_at) if call.dispatched_at else None,
                "finalized_at": _aware(call.finalized_at) if call.finalized_at else None,
                "evidence": _attempt_signals(fix.effective if fix and fix.effective is not None else call.evidence),
                "attribution": attributions[call.id].model_dump(mode="json") if call.id in attributions else None,
                "reservation": reserve.state if reserve else None,
            } for call, reserve, fix, _ in records],
        }


def _attempt_signals(payload: dict | None) -> dict | None:
    if payload is None:
        return None
    evidence = AttemptEvidence.model_validate(payload)
    return evidence.model_dump(mode="json", include={"native_usage", "outcome", "error_code", "latency_ms"})


@console_router.get("/console/routing", response_model=schema.RoutingView)
def routing(request: Request, response: Response, window: WindowPreset = "7d", limit: Limit = 50,
            start: datetime | None = None, end: datetime | None = None) -> dict[str, object]:
    _private(response)
    admin = _admin(request)
    actor = admin._check(P.LEARNING)
    start, end = _window(window, start, end)
    with get_db_session(admin.identity.sessions) as session:
        q = select(RoutingDecisionRecord, ProviderCall, AdaptiveDecisionRecord).join(
            RequestOwner, RequestOwner.request_id == RoutingDecisionRecord.accounting_id,
        ).join(ProviderCall, and_(ProviderCall.id == RoutingDecisionRecord.attempt_id,
                                  ProviderCall.request_id == RoutingDecisionRecord.accounting_id)).outerjoin(
            AdaptiveDecisionRecord, and_(AdaptiveDecisionRecord.request_id == RoutingDecisionRecord.accounting_id,
                                         AdaptiveDecisionRecord.scope == actor.scope),
        ).where(_owned(actor), RoutingDecisionRecord.at >= start, RoutingDecisionRecord.at < end)
        rows = session.execute(q.order_by(RoutingDecisionRecord.at.desc(), RoutingDecisionRecord.id.desc())
                               .limit(limit + 1)).all()
        return {"items": [{
            "decision": RoutingDecision.model_validate(record.payload).model_dump(mode="json"),
            "dispatched_at": _aware(call.dispatched_at) if call.dispatched_at else None,
            "status": call.status,
            "adaptive": _adaptive(adaptive),
        } for record, call, adaptive in rows[:limit]], "more": len(rows) > limit}


def _adaptive(row: AdaptiveDecisionRecord | None) -> dict[str, object] | None:
    if row is None:
        return None
    trace = DecisionTrace.model_validate(row.payload)
    return {"version": row.version_id, "experiment": row.experiment_id, "source": trace.source,
            "origin": trace.origin, "fingerprint": trace.policy_fingerprint, "revision": trace.pointer_revision,
            "cutoff": trace.context.cutoff, "task": trace.context.task, "complexity": trace.context.complexity,
            "static": trace.static.alias if trace.static else None,
            "selected": trace.selected.alias if trace.selected else None,
            "adjustments": [item.model_dump(mode="json", exclude={"sources"}) for item in trace.adjustments]}


@console_router.get("/console/diagnostics", response_model=schema.DiagnosticView)
def diagnostics(request: Request, response: Response, window: WindowPreset = "7d",
                start: datetime | None = None, end: datetime | None = None,
                origin: Literal["live", "unverified", "synthetic"] = "live") -> dict[str, object]:
    _private(response)
    admin = _admin(request)
    actor = admin._check(P.LEARNING)
    start, end = _window(window, start, end)
    try:
        cohort = read_history(admin.runtime.services(actor).learning, Window(start, end, datetime.now(UTC), 500), origin=origin)
        aggregate = summarize(tuple(diagnose(row) for row in cohort))
    except ValueError:
        raise ValidationAppError("Narrow the prediction evidence query.") from None
    return {"origin": origin, "requests": aggregate["requests"], "decisions": aggregate["decisions"], "items": [
        {"objective": key, "matched": stat.matched, "missing": stat.missing,
         "mae": str(stat.mae) if stat.mae is not None else None, "bias": str(stat.bias) if stat.bias is not None else None}
        for key, stat in aggregate["residuals"].items()
        if key == "latency" or key == "cost" and P.USAGE in actor.permissions
        or key == "quality" and P.QUALITY in actor.permissions
    ]}


@console_router.get("/console/quality", response_model=schema.QualityView)
def quality(request: Request, response: Response, window: WindowPreset = "7d",
            start: datetime | None = None, end: datetime | None = None,
            origin: Literal["live", "unverified", "synthetic"] = "live") -> dict[str, object]:
    _private(response)
    admin = _admin(request)
    actor = admin._check(P.QUALITY)
    start, end = _window(window, start, end)
    try:
        cohort = read_history(admin.runtime.services(actor).learning, Window(start, end, datetime.now(UTC), 500), origin=origin)
    except ValueError:
        raise ValidationAppError("Narrow the quality query.") from None
    groups: dict[tuple, dict] = {}
    delivered = replacements = 0
    feedback: Counter[tuple[str, str, str]] = Counter()
    for row in cohort:
        answer = row.delivered
        if answer is None:
            continue
        delivered += 1
        replacements += answer.purpose == "escalation"
        if P.FEEDBACK_READ in actor.permissions:
            superseded = {item.feedback.supersedes for item in row.feedback}
            feedback.update((item.reviewer.source, item.feedback.metric, item.feedback.value) for item in row.feedback
                            if item.id not in superseded and item.feedback.answer == answer.id)
        latest: dict[tuple, QualityPoint] = {}
        for assessment in row.assessments:
            for point in quality_points(assessment):
                if point.attempt != answer.id:
                    continue
                key = (point.method, point.metric, point.evaluator, point.rubric,
                       point.reference, point.population, point.provenance, point.scale)
                if key not in latest or latest[key].available_at < point.available_at:
                    latest[key] = point
        for key, point in latest.items():
            group = groups.setdefault(key, dict(zip(
                ("method", "metric", "evaluator", "rubric", "reference", "population", "provenance", "scale"),
                key, strict=True,
            )))
            group["evaluated"] = group.get("evaluated", 0) + 1
            group["correct"] = group.get("correct", 0) + int(point.passed is True)
            group["incorrect"] = group.get("incorrect", 0) + int(point.passed is False)
            if point.score is not None:
                group["scores"] = group.get("scores", []) + [str(point.score)]
    return {"origin": origin, "requested": len(cohort), "delivered": delivered, "replacements": replacements,
            "groups": list(groups.values()), "feedback_permitted": P.FEEDBACK_READ in actor.permissions,
            "feedback": [{"source": source, "metric": metric, "value": value, "count": count}
                         for (source, metric, value), count in sorted(feedback.items())]}


@console_router.get("/console/budgets", response_model=schema.BudgetView)
def budgets(request: Request, response: Response, limit: Limit = 20) -> dict[str, object]:
    _private(response)
    admin = _admin(request)
    actor = admin._check(P.BUDGET_READ)
    with get_db_session(admin.identity.sessions) as session:
        q = select(BudgetPeriod).join(Budget, Budget.id == BudgetPeriod.budget_id).where(Budget.scope == actor.scope)
        periods = session.scalars(q.order_by(BudgetPeriod.starts_at.desc(), BudgetPeriod.id).limit(limit + 1)).all()
        data = []
        for period in periods[:limit]:
            state = _balance(period)
            warnings, pending = admin.warnings(period.id)
            decisions = session.scalars(select(BudgetRoutingRecord).where(
                BudgetRoutingRecord.period_id == period.id,
            ).order_by(BudgetRoutingRecord.created_at.desc(), BudgetRoutingRecord.id.desc()).limit(51)).all()
            data.append({
                "id": period.id, "start": _aware(period.starts_at), "end": _aware(period.ends_at),
                "capacity": str(state.capacity), "settled": str(state.spent), "reserved": str(state.held),
                "exposed": str(state.exposed), "available": str(state.available), "blocked": state.blocked,
                "pending_warnings": pending,
                "warnings": [{"id": warning.id, "metric": warning.metric, "threshold_bps": warning.threshold_bps,
                              "severity": warning.severity, "at": _aware(warning.created_at)} for warning in warnings],
                "decisions": [{"id": row.id, "request": row.request_id, "result": row.result,
                               "reason": row.reason, "at": _aware(row.created_at)} for row in decisions[:50]],
                "more_decisions": len(decisions) > 50,
            })
        return {"items": data, "more": len(periods) > limit}


@console_router.get("/console/providers", response_model=schema.ProviderView)
def providers(request: Request, response: Response, window: WindowPreset = "7d",
              start: datetime | None = None, end: datetime | None = None) -> dict[str, object]:
    _private(response)
    admin = _admin(request)
    actor = admin._check(P.MODELS)
    configured = getattr(request.app.state, "providers", {})
    start, end = _window(window, start, end)
    evidence = []
    latency: dict = {}
    latency_bounded = True
    if P.USAGE in actor.permissions:
        with get_db_session(admin.identity.sessions) as session:
            q = select(ProviderCall.provider, ProviderCall.status, func.count(ProviderCall.id),
                       func.max(ProviderCall.dispatched_at)).join(
                RequestOwner, RequestOwner.request_id == ProviderCall.request_id,
            ).where(_owned(actor), ProviderCall.dispatched_at >= start, ProviderCall.dispatched_at < end).group_by(
                ProviderCall.provider, ProviderCall.status,
            ).limit(257)
            evidence = [{"provider": provider, "status": status, "count": count,
                         "latest_dispatch": _aware(latest) if latest else None}
                        for provider, status, count, latest in session.execute(q)]
            if len(evidence) > 256:
                raise ValidationAppError("Narrow the provider history query.")
            sample = select(ProviderCall.provider, ProviderCall.evidence).join(
                RequestOwner, RequestOwner.request_id == ProviderCall.request_id,
            ).join(
                LearningRequest, (LearningRequest.request_id == ProviderCall.request_id) & (LearningRequest.scope == actor.scope),
            ).where(_owned(actor), ProviderCall.dispatched_at >= start, ProviderCall.dispatched_at < end,
                    LearningRequest.mode == "unary", ProviderCall.status == "completed",
                    ProviderCall.purpose.in_(("original", "retry", "fallback")))
            rows = session.execute(sample.limit(1001)).all()
            latency_bounded = len(rows) <= 1000
            if latency_bounded:
                times: dict[str, list[float]] = defaultdict(list)
                for provider, payload in rows:
                    if payload is not None and (elapsed := AttemptEvidence.model_validate(payload).latency_ms) is not None:
                        times[provider].append(elapsed)
                latency = {provider: asdict(distribution(values)) for provider, values in times.items()}
    return {"configured": sorted(configured), "evidence": evidence, "evidence_permitted": P.USAGE in actor.permissions,
            "latency": latency, "latency_bounded": latency_bounded,
            "registry": {model.id: {"native": model.provider_model_name, "revision": model.model_revision,
                                    "context_tokens": model.context_window_tokens, "output_tokens": model.max_output_tokens}
                         for model in list_models()}}


@console_router.get("/console/policies", response_model=schema.PolicyView)
def policies(request: Request, response: Response) -> dict[str, object]:
    _private(response)
    admin = _admin(request)
    actor = admin._check(P.POLICY_READ)
    if admin.runtime.services(actor).registry is None:
        return {"available": False, "items": []}
    return {"available": True, "items": [{key: row[key] for key in ("revision", "version_id", "previous_id", "action", "at")}
                                        for row in admin.policy_history()]}


@console_router.get("/console/experiment", response_model=schema.ExperimentView)
def experiment(identity: UUID, request: Request, response: Response, window: WindowPreset = "7d") -> dict[str, object]:
    _private(response)
    admin = _admin(request)
    actor = admin._check(P.EXPERIMENT_READ)
    if admin.runtime.services(actor).registry is None:
        raise AccessDenied()
    start, end = _window(window, None, None)
    try:
        rows = admin.experiment(identity, Window(start, end, datetime.now(UTC), 500))
    except ValueError:
        raise OwnedResourceUnavailable() from None
    return {"items": [{**{key: row[key] for key in ("id", "request", "mode", "dispatch", "delivery", "financial_denial",
                                                   "control_version", "candidate_version", "original", "delivered")},
                       "known_request_usd": str(row["known_request_usd"]) if row["known_request_usd"] is not None else None,
                       "complete_request_usd": str(row["complete_request_usd"]) if row["complete_request_usd"] is not None else None}
                      for row in rows]}


@console_router.get("/console/audit", response_model=schema.AuditView)
def audit(request: Request, response: Response, limit: Limit = 25) -> dict[str, object]:
    _private(response)
    admin = _admin(request)
    admin._check(P.AUDIT_READ)
    if admin.runtime.audit is None:
        return {"available": False, "items": []}
    return {"available": True, "items": [{"id": row.id, "at": _aware(row.at), "event": row.event, "result": row.result}
                                         for row in admin.audit_events(limit=limit)]}
