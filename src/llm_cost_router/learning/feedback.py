"""Trusted internal answer receipts and append-only reviewer observations."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import Field
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker
from llm_cost_router.auth.ownership import require_project_scope

from llm_cost_router.classifier.categorization import Category
from llm_cost_router.classifier.complexity import Level
from llm_cost_router.cost.ledger import lock_request
from llm_cost_router.cost.ledger_evidence import safe_identifier
from llm_cost_router.database.learning_models import FeedbackRecord, LearningAssessment, LearningRequest
from llm_cost_router.database.ledger_models import AccountingRequest, ProviderCall, QualityAuditRecord
from llm_cost_router.database.session import get_db_session
from llm_cost_router.evaluation.contracts import Frozen
from llm_cost_router.evaluation.judge import JudgeStop, _check_payload
from llm_cost_router.router.decision import RoutingDecision
from llm_cost_router.verification.replacement import ReplacementDecision
from llm_cost_router.verification.selective import VerificationDecision

Origin = Literal["live", "synthetic", "unverified"]
Source = Literal["user", "operator"]
Metric = Literal["satisfaction", "correctness", "task_completion"]
Reason = Literal["incorrect_content", "incomplete_answer", "unhelpful", "format_mismatch", "latency",
                 "successful_task", "other"]
Label = Annotated[str, Field(strict=True, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")]
AnswerMode = Literal["unary", "stream"]
_DELIVERED = ("json_sent", "sse_terminal")


def utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("Evidence cutoffs require an explicit timezone.")
    return value.astimezone(UTC)


def db_utc(value: datetime) -> datetime:
    """SQLite returns naive datetimes for UTC columns used by these fixtures."""
    return utc(value if value.tzinfo is not None else value.replace(tzinfo=UTC))


def check_schema(sessions: sessionmaker[Session]) -> None:
    with get_db_session(sessions) as session:
        for model in (LearningRequest, LearningAssessment, FeedbackRecord):
            session.execute(select(model).limit(0))


class FeedbackDenied(ValueError):
    """Controlled answer ownership or correction conflict."""


def _safe_payload(value: str, bound: int) -> None:
    if len(value.encode("utf8")) > bound:
        raise FeedbackDenied("Evidence is outside the supported bounds.")
    try:
        _check_payload(value)
    except JudgeStop:
        raise FeedbackDenied("Evidence contains a protected identifier.") from None


class Scope(Frozen):
    deployment: Label


class Reviewer(Frozen):
    scope: Scope
    pseudonym: Label
    source: Source


class Feedback(Frozen):
    request: UUID
    answer: UUID
    metric: Metric
    value: Literal["positive", "negative"]
    reason: Reason = "other"
    supersedes: UUID | None = None


class Observation(Frozen):
    id: UUID
    reviewer: Reviewer
    feedback: Feedback
    revision: int
    available_at: datetime
    version: Literal["feedback-v1"] = "feedback-v1"


def observation(scope: Scope, row: FeedbackRecord) -> Observation:
    return Observation(
        id=row.id, reviewer=Reviewer(scope=scope, pseudonym=row.reviewer, source=row.source),
        feedback=Feedback(request=row.request_id, answer=row.attempt_id, metric=row.metric, value=row.value,
                          reason=row.reason, supersedes=row.supersedes),
        revision=row.revision, available_at=db_utc(row.recorded_at),
    )


class LearningStore:
    """Construct from operator configuration. No request parameter selects its scope."""

    def __init__(self, sessions: sessionmaker[Session], scope: Scope, *, origin: Origin = "unverified",
                 clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.sessions, self.scope, self.origin, self.clock = sessions, scope, origin, clock

    def owned(self, session: Session, request_id: UUID) -> LearningRequest:
        row = session.get(LearningRequest, request_id)
        if row is None or row.scope != self.scope.deployment:
            raise FeedbackDenied("The evidence target is unavailable to this scope.")
        return row

    def enroll(self, request_id: UUID, *, mode: AnswerMode, task: Category, complexity: Level, synthetic: bool = False) -> None:
        with get_db_session(self.sessions) as session:
            require_project_scope(session, request_id, self.scope.deployment)
            lock_request(session, request_id)
            session.add(LearningRequest(
                request_id=request_id, scope=self.scope.deployment, origin="synthetic" if synthetic else self.origin,
                mode=mode, task=task, complexity=complexity, enrolled_at=utc(self.clock()),
            ))

    def receipt(
        self, request_id: UUID, answer_id: UUID | None, *, complete: bool, delivery: str, partial: bool,
        decision: RoutingDecision | None, financial_denial: str | None,
    ) -> None:
        if delivery not in ("unknown", "failed", "disconnected", "sse_started", "sse_partial", *_DELIVERED):
            raise FeedbackDenied("Unsupported delivery state.")
        with get_db_session(self.sessions) as session:
            lock_request(session, request_id)
            row = self.owned(session, request_id)
            if row.receipt_at is not None:
                return
            selection = session.scalar(select(QualityAuditRecord).where(
                QualityAuditRecord.request_id == request_id, QualityAuditRecord.slot == "selection",
            ))
            if selection:
                selected = ReplacementDecision.model_validate(selection.payload).selected
                if (selected.attempt_id if selected else None) != answer_id:
                    raise FeedbackDenied("The receipt disagrees with the recorded response selection.")
            if answer_id is not None:
                attempt = session.get(ProviderCall, answer_id)
                if attempt is None or attempt.request_id != request_id or attempt.purpose in ("reference", "judge", "verification"):
                    raise FeedbackDenied("The answer does not belong to the request.")
                complete = complete and attempt.status == "completed" and (attempt.evidence or {}).get("outcome") == "completed"
            row.answer_id, row.complete, row.delivery, row.partial = answer_id, complete and answer_id is not None, delivery, partial
            row.receipt_at = utc(self.clock())
            self._settled(session, row, row.receipt_at)
            if decision is not None:
                try:
                    _safe_payload(decision.model_dump_json(), 262144)
                except FeedbackDenied:
                    pass
                else:
                    row.decision_id, row.decision = decision.id, decision.model_dump(mode="json")
            if financial_denial and len(financial_denial) <= 40 and safe_identifier(financial_denial):
                row.financial_denial = financial_denial

    def replay(self, request_id: UUID, delivered: str) -> None:
        if delivered != "json_sent":
            return
        with get_db_session(self.sessions) as session:
            lock_request(session, request_id)
            row = self.owned(session, request_id)
            if (row.mode == "unary" and row.complete and not row.partial and row.answer_id is not None
                    and row.replayed_at is None and row.delivery not in _DELIVERED):
                row.replayed_at = utc(self.clock())

    def assessment(self, decision: VerificationDecision) -> None:
        # B14 and durable workers already have their own authoritative records.
        identity, attempt = decision.accounting_id, decision.foreground_attempt
        if identity is None or attempt is None or not (decision.local or decision.judge):
            return
        if decision.status not in ("local", "completed", "failed", "cancelled") or decision.timing != "post_delivery":
            return
        _safe_payload(decision.model_dump_json(), 65536)
        with get_db_session(self.sessions) as session:
            lock_request(session, identity)
            row = self.owned(session, identity)
            recorded_at = utc(self.clock())
            self._settled(session, row, recorded_at)
            if session.get(LearningAssessment, identity) is None:
                session.add(LearningAssessment(request_id=identity, attempt_id=attempt, evidence_id=decision.id,
                                               recorded_at=recorded_at, payload=decision.model_dump(mode="json")))

    @staticmethod
    def _settled(session: Session, row: LearningRequest, at: datetime) -> None:
        parent = session.get(AccountingRequest, row.request_id)
        if (row.settled_at is None and parent and parent.foreground_closed
                and parent.verification in ("not_required", "completed", "failed")):
            row.settled_at = at

    def submit(self, reviewer: Reviewer, feedback: Feedback) -> Observation:
        if reviewer.scope != self.scope or not safe_identifier(reviewer.pseudonym):
            raise FeedbackDenied("The reviewer is outside the authorized scope.")
        with get_db_session(self.sessions) as session:
            lock_request(session, feedback.request)
            row = self.owned(session, feedback.request)
            if (row.answer_id != feedback.answer or not row.complete or row.partial
                    or row.delivery not in _DELIVERED and row.replayed_at is None):
                raise FeedbackDenied("Feedback requires the recorded complete delivered answer.")
            current = session.scalar(select(FeedbackRecord).where(
                FeedbackRecord.request_id == feedback.request, FeedbackRecord.reviewer == reviewer.pseudonym,
                FeedbackRecord.source == reviewer.source, FeedbackRecord.metric == feedback.metric,
            ).order_by(FeedbackRecord.revision.desc()).limit(1))
            if current is not None:
                if (current.value, current.reason) == (feedback.value, feedback.reason) and (
                    feedback.supersedes is None or current.supersedes == feedback.supersedes
                ):
                    return observation(self.scope, current)
                if feedback.supersedes != current.id:
                    raise FeedbackDenied("A changed observation must explicitly supersede its current revision.")
            elif feedback.supersedes is not None:
                raise FeedbackDenied("The superseded observation is unavailable.")
            accepted = FeedbackRecord(
                id=uuid4(), request_id=feedback.request, attempt_id=feedback.answer, reviewer=reviewer.pseudonym,
                source=reviewer.source, metric=feedback.metric, value=feedback.value, reason=feedback.reason,
                revision=current.revision + 1 if current else 1, supersedes=feedback.supersedes, recorded_at=utc(self.clock()),
            )
            session.add(accepted)
            return observation(self.scope, accepted)

    def feedback(self, request_id: UUID, *, as_of: datetime | None = None, limit: int = 200,
                 effective: bool = True) -> tuple[Observation, ...]:
        if not 1 <= limit <= 1000:
            raise ValueError("Feedback inspection requires a bounded limit.")
        cutoff = utc(as_of or self.clock())
        with get_db_session(self.sessions) as session:
            self.owned(session, request_id)
            rows = session.scalars(select(FeedbackRecord).where(
                FeedbackRecord.request_id == request_id, FeedbackRecord.recorded_at <= cutoff,
            ).order_by(FeedbackRecord.recorded_at, FeedbackRecord.revision, FeedbackRecord.id).limit(limit + 1)).all()
            if len(rows) > limit:
                raise ValueError("Feedback exceeds the inspection bound.")
            superseded = {row.supersedes for row in rows} if effective else set()
            return tuple(observation(self.scope, row) for row in rows if row.id not in superseded)
