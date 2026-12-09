"""One request-local version snapshot, optional adaptation and accounted experimentation."""

from dataclasses import dataclass
from datetime import UTC, datetime
from secrets import randbelow
from collections.abc import Callable
from decimal import Decimal
from typing import Literal, TypedDict
from uuid import UUID

from pydantic import AwareDatetime
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from llm_cost_router.budget.routing import RoutingFinance
from llm_cost_router.cost.ledger import lock_request
from llm_cost_router.cost.money import sum_known_amounts
from llm_cost_router.database.adaptive_models import AdaptiveDecisionRecord
from llm_cost_router.database.learning_models import LearningRequest
from llm_cost_router.database.session import get_db_session
from llm_cost_router.learning.adaptation import Adjustment, AdaptivePolicy, Context, Evidence, fingerprint, rerank, retrieve
from llm_cost_router.learning.experiments import Choice, ExperimentSnapshot, ExperimentStore, Probability, choose
from llm_cost_router.learning.feedback import LearningStore, Observation, Origin
from llm_cost_router.learning.history import QualityPoint, Window, quality_points, read_history
from llm_cost_router.learning.registry import PolicyRegistry, RegistryConflict, Snapshot
from llm_cost_router.router.prediction_evidence import Frozen
from llm_cost_router.router.profiles import CandidateProfiles
from llm_cost_router.router.ranking import Ranking, Selection, rank_candidates


class DecisionTrace(Frozen):
    version: Literal["adaptive-decision-v1"] = "adaptive-decision-v1"
    policy_fingerprint: str
    adaptive_fingerprint: str | None
    pointer_revision: int
    context: Context
    origin: Origin
    static: Selection | None
    adaptive: Selection | None
    selected: Selection | None
    adjustments: tuple[Adjustment, ...]
    source: Literal["scoped_b20_history"] = "scoped_b20_history"
    experiment_fingerprint: str | None = None
    experiment_candidate: UUID | None = None
    assignment: Choice | None = None
    shadow: Selection | None = None
    experiment_state: str = "disabled"
    financial: bool = False
    decided_at: AwareDatetime


@dataclass(frozen=True)
class RequestSnapshot:
    policy: Snapshot
    at: datetime
    experiment: ExperimentSnapshot | None
    experiment_state: str


class OutcomeRow(TypedDict):
    id: UUID
    request: UUID
    mode: str
    control_version: UUID
    candidate_version: UUID | None
    assigned: Selection | None
    propensity: Probability | None
    shadow: Selection | None
    selected: Selection | None
    context: str
    original: UUID | None
    original_model: str | None
    dispatch: str
    financial_denial: str | None
    delivery: str | None
    delivered: UUID | None
    cost_available_at: datetime | None
    original_usd: Decimal | None
    known_request_usd: Decimal | None
    complete_request_usd: Decimal | None
    latency_ms: float | None
    quality: tuple[QualityPoint, ...]
    feedback: tuple[Observation, ...]
    attempt_purposes: tuple[str, ...]


class AdaptiveRuntime:
    def __init__(self, registry: PolicyRegistry, learning: LearningStore, *, experiment_id: UUID | None = None,
                 synthetic: bool = False, draw: Callable[[int], int] = randbelow,
                 authorize: Callable[[Session, UUID], None] | None = None) -> None:
        if registry.scope != learning.scope or (synthetic and learning.origin != "synthetic"):
            raise RegistryConflict("Adaptive runtime requires its configured trusted evidence scope.")
        self.registry, self.learning, self.synthetic = registry, learning, synthetic
        self.experiment_id, self.draw = experiment_id, draw
        self.authorize = authorize
        self.experiments = ExperimentStore(registry, synthetic_execution=synthetic)

    def snapshot(self) -> RequestSnapshot:
        policy = self.registry.resolve()
        at = datetime.now(UTC)
        experiment = None
        state = "disabled" if self.experiment_id is None else "stopped_or_unavailable"
        if self.experiment_id is not None:
            try:
                experiment = self.experiments.resolve(self.experiment_id, policy, at)
            except (SQLAlchemyError, ValueError):
                pass
        return RequestSnapshot(policy, at, experiment, state if experiment is None else "available")

    def select(
        self, decision_id: UUID, request_id: UUID, snapshot: RequestSnapshot, context: Context,
        baseline: Ranking, profiles: CandidateProfiles, legacy: Selection, finance: RoutingFinance | None,
    ) -> Ranking:
        origin: Origin = "synthetic" if self.synthetic else "live"
        retrieved: dict[tuple[int, int], Evidence] = {}

        def adapt(ranking: Ranking, policy: AdaptivePolicy | None) -> tuple[Ranking, tuple[Adjustment, ...]]:
            if policy is None or not policy.enabled:
                return ranking, ()
            key = (policy.window_hours, policy.limit)
            if key not in retrieved:
                try:
                    retrieved[key] = retrieve(self.learning, policy, context, synthetic=self.synthetic)
                except (SQLAlchemyError, ValueError):
                    retrieved[key] = Evidence((), origin, available=False)
            return rerank(ranking, policy, context, retrieved[key], experimental_synthetic=self.synthetic)

        active, adjusted = adapt(baseline, snapshot.policy.bundle.adaptive)
        experiment = snapshot.experiment
        candidate = None
        choice = None
        state = snapshot.experiment_state
        if experiment is not None:
            candidate, choice, state = self._experiment(experiment, context, profiles, baseline, active, legacy, finance, adapt)
        final = active
        with get_db_session(self.registry.sessions) as session:
            if self.authorize is not None:
                self.authorize(session, request_id)
            lock_request(session, request_id)
            owned = session.get(LearningRequest, request_id)
            if owned is None or owned.scope != self.registry.scope.deployment:
                raise RegistryConflict("Policy decisions require a scoped accounting request.")
            previous = session.scalar(select(AdaptiveDecisionRecord.id).where(AdaptiveDecisionRecord.request_id == request_id))
            if previous is not None:
                raise RegistryConflict("The request already has an original adaptive decision.")
            if experiment and state in ("shadow", "controlled"):
                if not self.experiments.reserve(session, experiment, datetime.now(UTC)):
                    candidate, choice, state = None, None, "stopped_or_capped"
                elif choice is not None:
                    final = active.model_copy(update={"selected": choice.selected})
            trace = DecisionTrace(
                policy_fingerprint=snapshot.policy.bundle.fingerprint,
                adaptive_fingerprint=snapshot.policy.bundle.adaptive.fingerprint if snapshot.policy.bundle.adaptive else None,
                pointer_revision=snapshot.policy.revision, context=context, origin=origin, static=baseline.selected,
                adaptive=active.selected, selected=final.selected, adjustments=adjusted,
                experiment_fingerprint=experiment.definition.fingerprint if experiment else None,
                experiment_candidate=experiment.definition.candidate if experiment else None, assignment=choice,
                shadow=candidate if state == "shadow" else None, experiment_state=state,
                financial=finance is not None, decided_at=datetime.now(UTC),
            )
            raw = trace.model_dump_json()
            if len(raw.encode()) > 262144:
                raise RegistryConflict("Adaptive decision evidence exceeds its bounded size.")
            session.add(AdaptiveDecisionRecord(id=decision_id, request_id=request_id, scope=self.registry.scope.deployment,
                                               version_id=snapshot.policy.id, experiment_id=experiment.definition.id if experiment else None,
                                               created_at=trace.decided_at, payload=trace.model_dump(mode="json")))
        return final

    def _experiment(self, experiment: ExperimentSnapshot, context: Context, profiles: CandidateProfiles,
                    baseline: Ranking, active: Ranking, legacy: Selection, finance: RoutingFinance | None, adapt):
        config = experiment.definition
        if (config.tasks and context.task not in config.tasks) or active.status != "ranked" or active.selected is None:
            return None, None, "unsupported_context"
        if context.mode == "stream" and config.mode == "controlled":
            return None, None, "unsupported_stream"
        admissible = {row.eligibility.identity for row in baseline.candidates if row.status == "ranked"}
        if config.mode == "controlled":
            if not self.synthetic or finance is None or config.maximum_hold_usd is None:
                return None, None, "financial_protection_unavailable"
            admissible &= {row.identity for row in finance.candidates if row.reason == "fits_snapshot" and row.proposal is not None
                           and row.proposal.amount <= config.maximum_hold_usd}
        def permit(row):
            return (row.eligibility.identity in admissible and
                    (not config.aliases or row.eligibility.alias in config.aliases))
        ranked = rank_candidates(profiles, experiment.candidate.routing, mode=context.mode, legacy=legacy,
                                 experimental_synthetic=self.synthetic, financial_filter=permit)
        candidate, adjustments = adapt(ranked, experiment.candidate.adaptive)
        if not candidate.selected or candidate.status != "ranked":
            return None, None, "no_eligible_experiment_action"
        if config.require_adaptive_support and not any(x.support == "compatible" and x.identity == candidate.selected.identity
                                                       for x in adjustments):
            return None, None, "evidence_unavailable"
        if config.mode == "shadow":
            return candidate.selected, None, "shadow"
        eligible = tuple(Selection(alias=row.eligibility.alias, identity=row.eligibility.identity)
                         for row in candidate.candidates if row.status == "ranked")
        return candidate.selected, choose(candidate.selected, eligible, config.epsilon_bps, draw=self.draw), "controlled"


def outcomes(runtime: AdaptiveRuntime, experiment: UUID, window: Window) -> tuple[OutcomeRow, ...]:
    """Read-only intention-to-treat rows. Reward evidence retains B20 availability."""
    history = {row.features.request: row for row in read_history(
        runtime.learning, window, origin="synthetic" if runtime.synthetic else "live",
    )}
    with get_db_session(runtime.registry.sessions) as session:
        rows = session.scalars(select(AdaptiveDecisionRecord).where(
            AdaptiveDecisionRecord.scope == runtime.registry.scope.deployment, AdaptiveDecisionRecord.experiment_id == experiment,
            AdaptiveDecisionRecord.created_at <= window.as_of, AdaptiveDecisionRecord.request_id.in_(history),
        ).order_by(AdaptiveDecisionRecord.created_at, AdaptiveDecisionRecord.id)).all()
    result: list[OutcomeRow] = []
    for row in rows:
        trace = DecisionTrace.model_validate(row.payload)
        item = history[row.request_id]
        original = next((a for a in item.attempts if a.purpose == "original"), None)
        actual = item.delivered
        result.append({
            "id": row.id, "request": row.request_id, "mode": trace.experiment_state, "control_version": row.version_id,
            "candidate_version": trace.experiment_candidate, "assigned": trace.assignment.selected if trace.assignment else None,
            "propensity": trace.assignment.propensity if trace.assignment else None, "shadow": trace.shadow, "selected": trace.selected,
            "context": fingerprint(trace.context.model_dump(mode="json", exclude={"request"})),
            "original": original.id if original else None, "original_model": original.model if original else None,
            "dispatch": original.status if original else "no_dispatch" if item.receipt_at else "unobserved",
            "financial_denial": item.financial_denial, "delivery": item.delivery, "delivered": actual.id if actual else None,
            "cost_available_at": original.cost_available_at if original else None,
            "original_usd": original.known_usd if original else None, "known_request_usd": sum_known_amounts(a.known_usd for a in item.attempts),
            "complete_request_usd": item.complete_usd, "latency_ms": original.adapter_ms if original else None,
            "quality": tuple(p for entry in item.assessments for p in quality_points(entry) if actual and p.attempt == actual.id),
            "feedback": item.feedback, "attempt_purposes": tuple(a.purpose for a in item.attempts),
        })
    return tuple(result)
