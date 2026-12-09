"""Scoped, read-only projections over the authoritative request and attempt records."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, localcontext
from math import ceil
from typing import Any
from uuid import UUID

from sqlalchemy import select

from llm_cost_router.cost.ledger_evidence import AttemptEvidence, EstimateSnapshot
from llm_cost_router.cost.money import sum_known_amounts
from llm_cost_router.cost.pricing import PricingContext
from llm_cost_router.database.background_models import BackgroundJob
from llm_cost_router.database.budget_models import Reservation
from llm_cost_router.database.budget_policy_models import BudgetRoutingRecord
from llm_cost_router.database.learning_models import FeedbackRecord, LearningAssessment, LearningRequest
from llm_cost_router.database.ledger_models import ProviderCall, QualityAuditRecord, ReconciliationRecord, RoutingDecisionRecord
from llm_cost_router.database.session import get_db_session
from llm_cost_router.observability.telemetry import measure, observe, observed
from llm_cost_router.learning.feedback import LearningStore, Observation, Origin, db_utc, observation, utc
from llm_cost_router.learning.stats import MINIMUM, Distribution, Proportion, distribution, proportion
from llm_cost_router.router.decision import RoutingDecision
from llm_cost_router.verification.selective import VerificationDecision

DELIVERED = {"sse_terminal", "json_sent"}
DETAIL_LIMIT = 10000


@dataclass(frozen=True)
class Window:
    start: datetime
    end: datetime
    as_of: datetime
    limit: int = 500

    def __post_init__(self) -> None:
        if not utc(self.start) < utc(self.end) or not 1 <= self.limit <= 500:
            raise ValueError("History requires a bounded nonempty half-open window.")


@dataclass(frozen=True)
class Features:
    request: UUID
    origin: str
    task: str
    complexity: str
    mode: str
    available_at: datetime
    scope: str


def features(row: LearningRequest, as_of: datetime) -> Features | None:
    at = db_utc(row.enrolled_at)
    return Features(row.request_id, row.origin, row.task, row.complexity, row.mode, at, row.scope) if at <= utc(as_of) else None


@dataclass(frozen=True)
class Attempt:
    id: UUID
    request: UUID
    purpose: str
    provider: str
    model: str
    dispatched_at: datetime
    finalized_at: datetime | None
    status: str
    reported_model: str | None
    response_outcome: str | None
    adapter_ms: float | None
    known_usd: Decimal | None
    complete_usd: Decimal | None
    corrected_at: datetime | None
    cost_available_at: datetime | None
    price_id: str | None
    estimate_usd: Decimal | None
    reserved_usd: Decimal | None
    error_code: str | None
    price_revision: str | None = None
    price_context: PricingContext | None = None
    timeout_boundary: str | None = None


def _available(value: datetime | None, cutoff: datetime) -> datetime | None:
    return db_utc(value) if value is not None and db_utc(value) <= cutoff else None


def _attempt(call: ProviderCall, correction: ReconciliationRecord | None, hold: Reservation | None,
             cutoff: datetime) -> Attempt:
    dispatched = _available(call.dispatched_at, cutoff)
    if dispatched is None:
        raise ValueError("The dispatch marker falls outside the observation.")
    final = _available(call.finalized_at, cutoff)
    corrected = _available(correction.applied_at, cutoff) if correction and final else None
    raw = correction.effective if correction and corrected else call.evidence
    evidence = AttemptEvidence.model_validate(raw) if final and raw else None
    observed = AttemptEvidence.model_validate(call.evidence) if final and call.evidence else None
    estimate = EstimateSnapshot.model_validate(call.estimate) if call.estimate else None
    known = complete = None
    if evidence and evidence.currency == "USD":
        known = evidence.total if evidence.total is not None else evidence.subtotal
        if not set(evidence.separate_charges) - {"infrastructure_cost_unobserved"}:
            complete = evidence.total
    return Attempt(
        call.id, call.request_id, call.purpose, call.provider, call.requested_model, dispatched, final,
        call.status if final and call.status != "not_dispatched" else "ambiguous",
        observed.reported_model if observed else None, observed.outcome if observed else None,
        observed.latency_ms if observed and observed.received_response and observed.status == "completed" else None,
        known, complete, corrected, (corrected or final) if known is not None else None,
        evidence.price.id if evidence and evidence.price else None,
        estimate.total if estimate and estimate.currency == "USD" and db_utc(estimate.at) <= cutoff else None,
        hold.amount if hold and _available(hold.created_at, cutoff) else None,
        observed.error_code if observed else None, evidence.price.revision if evidence and evidence.price else None,
        evidence.context if evidence else None, observed.timeout_boundary if observed else None,
    )


@dataclass(frozen=True)
class Assessment:
    source: str
    decision: VerificationDecision
    available_at: datetime


@dataclass(frozen=True)
class QualityPoint:
    attempt: UUID
    method: str
    metric: str
    evaluator: str
    rubric: str
    reference: str | None
    population: str
    provenance: str
    scale: tuple[int, int]
    score: Decimal | None
    passed: bool | None
    available_at: datetime


def quality_points(record: Assessment) -> tuple[QualityPoint, ...]:
    decision = record.decision
    attempt = decision.foreground_attempt
    if attempt is None:
        return ()
    local, judge = decision.local, decision.judge
    local_points = tuple(
        QualityPoint(attempt, "deterministic", f"{m.metric.id}/{m.metric.version}",
                     f"{local.evaluator.id}/{local.evaluator.version}", f"{local.rubric.id}/{local.rubric.version}",
                     f"{local.dataset.id}/{local.dataset.version}", local.population, local.provenance, (0, 1),
                     m.score, m.passed, record.available_at)
        for m in local.metrics if m.status == "evaluated" and (m.score is not None or m.passed is not None)
    ) if local and local.status in ("evaluated", "partial") else ()
    judge_points = tuple(
        QualityPoint(attempt, "judge", m.dimension, f"{judge.evaluator.id}/{judge.evaluator.version}",
                     f"{judge.rubric.id}/{judge.rubric.version}",
                     f"{judge.reference_identity.id}/{judge.reference_identity.version}" if judge.reference_identity else None,
                     judge.population, judge.provenance, (1, 5), Decimal(m.score), None, record.available_at)
        for m in judge.scores
    ) if judge and judge.status == "evaluated" else ()
    return local_points + judge_points


@dataclass(frozen=True)
class RequestHistory:
    features: Features
    attempts: tuple[Attempt, ...]
    answer: UUID | None
    complete: bool
    delivery: str | None
    partial: bool
    receipt_at: datetime | None
    replayed_at: datetime | None
    decision: RoutingDecision | None
    finance: dict[str, Any] | None
    financial_denial: str | None
    assessments: tuple[Assessment, ...]
    feedback: tuple[Observation, ...]

    @property
    def delivered(self) -> Attempt | None:
        if self.delivery not in DELIVERED and self.replayed_at is None:
            return None
        return next((attempt for attempt in self.attempts if attempt.id == self.answer), None)

    @property
    def complete_usd(self) -> Decimal | None:
        if self.receipt_at and self.attempts and all(a.complete_usd is not None for a in self.attempts):
            if not any(a.status == "ambiguous" for a in self.attempts) and self.closed:
                return sum_known_amounts(a.complete_usd for a in self.attempts)
        return None

    closed: bool = False


@observed("history.read")
def read_history(store: LearningStore, window: Window, *, origin: Origin = "live") -> tuple[RequestHistory, ...]:
    """Return a bounded cohort or reject it rather than silently computing statistics on a prefix."""
    cutoff = utc(window.as_of)
    with get_db_session(store.sessions) as session:
        dialect = session.get_bind().dialect.name
        if dialect == "postgresql":
            session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
        elif dialect == "sqlite":
            session.connection().exec_driver_sql("BEGIN")
        with observe("history.query"):
            roots = session.scalars(select(LearningRequest).where(
                LearningRequest.scope == store.scope.deployment, LearningRequest.origin == origin,
                LearningRequest.enrolled_at >= utc(window.start), LearningRequest.enrolled_at < utc(window.end),
                LearningRequest.enrolled_at <= cutoff,
            ).order_by(LearningRequest.enrolled_at, LearningRequest.request_id).limit(window.limit + 1)).all()
        if len(roots) > window.limit:
            raise ValueError("Request cohort exceeds the history bound.")
        if not roots:
            measure("history.read", "queries", 1)
            measure("history.read", "rows", 0)
            return ()
        ids = [row.request_id for row in roots]
        visible_decisions = [row.decision_id for row in roots if row.decision_id and _available(row.receipt_at, cutoff)]
        with observe("history.query"):
            finance_rows = session.scalars(select(BudgetRoutingRecord).where(
                BudgetRoutingRecord.id.in_(visible_decisions), BudgetRoutingRecord.created_at <= cutoff,
            )).all()
        finance = {row.id: row for row in finance_rows}
        with observe("history.query"):
            decision_rows = session.scalars(select(RoutingDecisionRecord).where(
                RoutingDecisionRecord.accounting_id.in_(ids), RoutingDecisionRecord.at <= cutoff,
            )).all()
        decisions = {row.accounting_id: RoutingDecision.model_validate(row.payload) for row in decision_rows}
        attempts: dict[UUID, list[Attempt]] = defaultdict(list)
        with observe("history.query"):
            call_rows = session.execute(select(ProviderCall, ReconciliationRecord, Reservation).outerjoin(
                ReconciliationRecord, (ReconciliationRecord.attempt_id == ProviderCall.id) & (ReconciliationRecord.slot == "accounting"),
            ).outerjoin(Reservation, Reservation.attempt_id == ProviderCall.id).where(
                ProviderCall.request_id.in_(ids), ProviderCall.dispatched_at <= cutoff,
            ).order_by(ProviderCall.request_id, ProviderCall.sequence).limit(DETAIL_LIMIT + 1)).all()
        if len(call_rows) > DETAIL_LIMIT:
            raise ValueError("Attempt cohort exceeds the history bound.")
        for call, correction, hold in call_rows:
            attempts[call.request_id].append(_attempt(call, correction, hold, cutoff))
        feedback: dict[UUID, list[Observation]] = defaultdict(list)
        with observe("history.query"):
            votes = session.scalars(select(FeedbackRecord).where(
                FeedbackRecord.request_id.in_(ids), FeedbackRecord.recorded_at <= cutoff,
            ).order_by(FeedbackRecord.recorded_at, FeedbackRecord.revision, FeedbackRecord.id).limit(DETAIL_LIMIT + 1)).all()
        if len(votes) > DETAIL_LIMIT:
            raise ValueError("Feedback cohort exceeds the history bound.")
        superseded = {vote.supersedes for vote in votes}
        for vote in votes:
            if vote.id not in superseded:
                feedback[vote.request_id].append(observation(store.scope, vote))
        assessments: dict[UUID, dict[UUID, Assessment]] = defaultdict(dict)
        with observe("history.query"):
            jobs = session.scalars(select(BackgroundJob).where(BackgroundJob.request_id.in_(ids),
                                                                BackgroundJob.completed_at <= cutoff)).all()
        with observe("history.query"):
            audited = session.scalars(select(QualityAuditRecord).where(
                QualityAuditRecord.request_id.in_(ids), QualityAuditRecord.created_at <= cutoff,
                QualityAuditRecord.slot.in_(("original_evaluation", "alternative_evaluation")),
            )).all()
        with observe("history.query"):
            local = session.scalars(select(LearningAssessment).where(
                LearningAssessment.request_id.in_(ids), LearningAssessment.recorded_at <= cutoff,
            )).all()
        measure("history.read", "queries", 8)
        measure("history.read", "rows", sum(map(len, (roots, finance_rows, decision_rows, call_rows, votes, jobs, audited, local))))
        with observe("history.cohort"):
            copies = [
                *((r.request_id, r.attempt_id, r.created_at, r.payload, "quality_audit") for r in audited),
                *((r.request_id, r.answer_attempt_id, r.completed_at, r.result, "worker") for r in jobs),
                *((r.request_id, r.attempt_id, r.recorded_at, r.payload, "in_process") for r in local),
            ]
            for identity, answer, at, payload, source in copies:
                if not payload or at is None:
                    continue
                decision = VerificationDecision.model_validate(payload)
                if (decision.accounting_id != identity or decision.foreground_attempt != answer
                        or utc(decision.at) > cutoff or origin == "live" and decision.origin != "authorized_observation"):
                    continue
                entry = Assessment(source, decision, db_utc(at))
                current = assessments[identity].get(decision.id)
                if current is None or entry.available_at < current.available_at:
                    assessments[identity][decision.id] = entry
            settled_workers = {job.request_id for job in jobs if job.state in ("completed", "failed")}
            result = []
            for row in roots:
                feature = features(row, cutoff)
                if feature is None:
                    continue
                receipt = _available(row.receipt_at, cutoff)
                decision = decisions.get(row.request_id)
                if row.decision and receipt:
                    frozen = RoutingDecision.model_validate(row.decision)
                    if utc(frozen.at) <= cutoff:
                        decision = frozen
                budget = finance.get(row.decision_id) if receipt else None
                result.append(RequestHistory(
                    feature, tuple(attempts[row.request_id]), row.answer_id if receipt else None, bool(receipt and row.complete),
                    row.delivery if receipt else None, bool(receipt and row.partial), receipt, _available(row.replayed_at, cutoff),
                    decision, {"result": budget.result, "reason": budget.reason, "evidence": budget.payload,
                               "attempt": budget.attempt_id, "available_at": db_utc(budget.created_at)} if budget else None,
                    row.financial_denial if receipt else None,
                    tuple(sorted(assessments[row.request_id].values(), key=lambda a: (a.available_at, a.decision.id))),
                    tuple(feedback[row.request_id]), bool(_available(row.settled_at, cutoff)) or row.request_id in settled_workers,
                ))
            return tuple(result)


@dataclass(frozen=True)
class Aggregate:
    attempts: int
    successful: int
    failed: int
    ambiguous: int
    other_terminal: int
    response_success: Proportion
    latency: Distribution
    known_costs: int
    complete_costs: int
    known_usd: Decimal | None
    complete_usd: Decimal | None
    incomplete_costs: int
    known_charge_summary: dict[str, Decimal | int | None]
    operational_breakdown: dict[str, int]
    latest_dispatch: datetime | None


def _numeric(values: list[Decimal]) -> dict[str, Decimal | int | None]:
    count = len(values)
    if not count:
        return {"samples": 0, "mean": None, "median": None, "p95": None}
    total = sum_known_amounts(values)
    assert total is not None
    with localcontext() as context:
        context.prec = 50
        mean = total / count
        if count < MINIMUM:
            return {"samples": count, "mean": mean, "median": None, "p95": None}
        ordered = sorted(values)
        return {"samples": count, "mean": mean, "median": (ordered[(count - 1) // 2] + ordered[count // 2]) / 2,
                "p95": ordered[ceil(.95 * count) - 1]}


def attempt_metrics(rows: tuple[Attempt, ...]) -> Aggregate:
    states = Counter(row.status for row in rows)
    success = sum(row.status == "completed" and row.response_outcome == "completed" for row in rows)
    failure = states["provider_failure"] + states["timeout"]
    complete = sum(row.complete_usd is not None for row in rows)
    known = [row.known_usd for row in rows if row.known_usd is not None]
    return Aggregate(
        len(rows), success, failure, states["ambiguous"], len(rows)-success-failure-states["ambiguous"],
        proportion(success, len(rows)), distribution([row.adapter_ms for row in rows if row.adapter_ms is not None]),
        len(known), complete, sum_known_amounts(known),
        sum_known_amounts(row.complete_usd for row in rows) if complete == len(rows) else None,
        len(rows) - complete, _numeric(known),
        {"failed": states["provider_failure"], "timeout": states["timeout"], "cancelled": states["cancelled"],
         "rate_limited": sum(row.error_code == "PROVIDER_RATE_LIMIT_EXCEEDED" for row in rows)},
        max((row.dispatched_at for row in rows), default=None),
    )


def cohort_metrics(rows: tuple[RequestHistory, ...]) -> dict[str, object]:
    attempts = tuple(a for row in rows for a in row.attempts)
    delivered = tuple(a for row in rows if (a := row.delivered) is not None)
    points = tuple(point for row in rows for evidence in row.assessments for point in quality_points(evidence))
    evaluated = {point.attempt for point in points}
    groups: dict[tuple[str, ...], list[Attempt]] = defaultdict(list)
    for row in rows:
        policy = row.decision.ranking.fingerprint if row.decision and row.decision.ranking else "unrecorded"
        for attempt in row.attempts:
            key = (row.features.scope, attempt.provider, attempt.model, attempt.reported_model or "unrecorded", attempt.purpose,
                   row.features.task, row.features.complexity, row.features.mode, policy, row.features.origin)
            groups[key].append(attempt)
    quality_groups: dict[tuple[object, ...], list[QualityPoint]] = defaultdict(list)
    for row in rows:
        policy = row.decision.ranking.fingerprint if row.decision and row.decision.ranking else "unrecorded"
        by_id = {attempt.id: attempt for attempt in row.attempts}
        for assessment in row.assessments:
            for point in quality_points(assessment):
                bound = by_id.get(point.attempt)
                if bound is None:
                    continue
                key = (row.features.scope, bound.provider, bound.model, bound.reported_model, row.features.task,
                       row.features.complexity, row.features.mode, policy, assessment.decision.quality.fingerprint,
                       row.features.origin, point.method, point.metric, point.evaluator, point.rubric,
                       point.reference, point.scale, point.population, point.provenance)
                quality_groups[key].append(point)
    return {
        "requests": len(rows), "attempts": attempt_metrics(attempts), "selected": attempt_metrics(delivered),
        "requests_with_dispatch": sum(bool(row.attempts) for row in rows),
        "precall_denials": sum(not row.attempts and row.financial_denial is not None for row in rows),
        "delivered_answers": len(delivered), "evaluated_answers": len(evaluated & {a.id for a in delivered}),
        "missing_quality_answers": len(delivered) - len(evaluated & {a.id for a in delivered}),
        "requests_with_complete_cost": sum(row.complete_usd is not None for row in rows),
        "request_delivery": dict(Counter(row.delivery or "unobserved" for row in rows)),
        "replayed_requests": sum(row.replayed_at is not None for row in rows),
        "known_request_usd": sum_known_amounts(a.known_usd for a in attempts),
        "provenance": dict(Counter(row.features.origin for row in rows)),
        "effective_feedback": dict(Counter(f"{vote.reviewer.source}:{vote.feedback.metric}:{vote.feedback.value}"
                                            for row in rows for vote in row.feedback)),
        "segments": [{"key": key, "metrics": attempt_metrics(tuple(value))} for key, value in sorted(groups.items())],
        "quality_segments": [{"key": key, "answers": len({p.attempt for p in values}), "measurements": len(values),
                              "score": _numeric([point.score for point in values if point.score is not None]),
                              "binary": proportion(sum(p.passed is True for p in values), sum(p.passed is not None for p in values))}
                             for key, values in quality_groups.items()],
    }
