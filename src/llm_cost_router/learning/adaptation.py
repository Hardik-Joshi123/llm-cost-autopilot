"""Bounded adjustment of B11 scores from compatible, already available evidence."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from hashlib import sha256
import json
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AwareDatetime, Field, model_validator

from llm_cost_router.learning.feedback import LearningStore, Origin
from llm_cost_router.learning.history import RequestHistory, Window, quality_points, read_history
from llm_cost_router.learning.stats import proportion
from llm_cost_router.models.capabilities import ProviderCapability as Cap
from llm_cost_router.router.eligibility import Eligibility, ModelIdentity
from llm_cost_router.router.policy import PositiveOrZero, _canonical
from llm_cost_router.router.prediction_evidence import Frozen, Identifier, Mode, QualityMethod
from llm_cost_router.router.ranking import PRECISION, SCORE_UNIT, RankedCandidate, Ranking, order_ranked, utility
from llm_cost_router.observability.telemetry import observed

Label = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}$")]


def fingerprint(data: object) -> str:
    return sha256(json.dumps(_canonical(data), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class BinaryMetric(Frozen):
    metric: Label
    evaluator: Label
    rubric: Label
    reference: Label
    population: Literal["selective", "documented_all", "fixture_suite"]

    @property
    def prediction_method(self) -> QualityMethod:
        return QualityMethod(method=f"deterministic:{self.metric}", evaluator=self.evaluator,
                             reference=f"{self.rubric}:{self.reference}", scale_min=0, scale_max=1,
                             selection="selective" if self.population == "selective" else "documented_all")


class AdaptivePolicy(Frozen):
    version: Literal["adaptive-ranking-v1"] = "adaptive-ranking-v1"
    id: Identifier
    scope: Label
    metric: BinaryMetric
    enabled: bool = True
    minimum: Annotated[int, Field(strict=True, ge=20, le=500)] = 20
    limit: Annotated[int, Field(strict=True, ge=20, le=500)] = 200
    window_hours: Annotated[int, Field(strict=True, ge=1, le=24 * 90)] = 24 * 30
    freshness_hours: Annotated[int, Field(strict=True, ge=1, le=24 * 90)] = 24 * 14
    weight: PositiveOrZero = Decimal(".4")
    maximum_adjustment: PositiveOrZero = Decimal(".10")
    hierarchy: Literal["task_complexity", "task_then_deployment"] = "task_complexity"
    missing: Literal["baseline", "require_evidence"] = "baseline"
    provenance: Literal["live"] = "live"
    allow_unversioned_live: bool = False

    @model_validator(mode="after")
    def bounded(self) -> Self:
        if (self.weight > Decimal(".5") or self.maximum_adjustment > Decimal(".2") or self.minimum > self.limit
                or self.freshness_hours > self.window_hours):
            raise ValueError("Invalid adaptive budget, time window or evidence threshold.")
        if not self.enabled and self.missing == "require_evidence":
            raise ValueError("Disabled adaptation cannot require evidence.")
        self.metric.prediction_method
        return self

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.model_dump())


class Context(Frozen):
    cutoff: AwareDatetime
    request: UUID | None = None
    task: Label
    complexity: Label
    mode: Mode


class Adjustment(Frozen):
    identity: ModelIdentity
    baseline: Decimal
    adjustment: Decimal
    score: Decimal
    support: Literal["compatible", "insufficient", "disabled", "unavailable", "unknown_context", "unversioned", "incompatible_objective"]
    cohort: Literal["task_complexity", "deployment"] | None = None
    eligible: int = 0
    measured: int = 0
    stale: int = 0
    operational: int = 0
    successful: int = 0
    known_cost: int = 0
    latency_samples: int = 0
    conservative: Decimal | None = None
    baseline_quality_utility: Decimal | None = None
    historical_quality_utility: Decimal | None = None
    quality_share: Decimal | None = None
    sources: tuple[UUID, ...] = ()


@dataclass(frozen=True)
class Evidence:
    rows: tuple[RequestHistory, ...]
    origin: Origin
    available: bool = True


def retrieve(store: LearningStore, policy: AdaptivePolicy, context: Context, *, synthetic: bool = False) -> Evidence:
    if policy.scope != store.scope.deployment:
        raise ValueError("The adaptive policy is outside the trusted learning scope.")
    origin: Origin = "synthetic" if synthetic else "live"
    cutoff = context.cutoff
    return Evidence(read_history(store, Window(cutoff - timedelta(hours=policy.window_hours), cutoff, cutoff, policy.limit),
                                 origin=origin), origin)


def _control(row: Eligibility) -> tuple[object, ...]:
    return (frozenset(row.explicit_capabilities), frozenset(row.default_capabilities), row.requested_max_tokens,
            row.context.input_method, row.context.limit_scope)


@observed("routing.match")
def _match(evidence: Evidence, context: Context, policy: AdaptivePolicy) -> dict[ModelIdentity, list]:
    matches: dict[ModelIdentity, list] = defaultdict(list)
    cutoff = context.cutoff
    for item in evidence.rows:
        feature, decision = item.features, item.decision
        if (feature.request == context.request or feature.scope != policy.scope or feature.origin != evidence.origin
                or feature.mode != context.mode or feature.available_at >= cutoff
                or feature.available_at < cutoff - timedelta(hours=policy.window_hours)):
            continue
        if not decision or not decision.ranking or not decision.attempt_id or not decision.execution_target or decision.at >= cutoff:
            continue
        anchor = next((a for a in item.attempts if a.id == decision.attempt_id and a.purpose == "original"), None)
        identity = decision.execution_target.identity
        if (anchor is None or anchor.request != feature.request or not anchor.finalized_at or anchor.finalized_at >= cutoff
                or (anchor.provider, anchor.model) != (identity.provider, identity.native_model)):
            continue
        source = next((x.eligibility for x in decision.ranking.candidates if x.eligibility.identity == identity), None)
        if source is not None:
            matches[identity].append((feature, anchor, source, item))
    return matches


def blend(baseline: Decimal, historical_utility: Decimal, policy: AdaptivePolicy, *,
          baseline_quality: Decimal, quality_share: Decimal) -> tuple[Decimal, Decimal]:
    if not all(value.is_finite() and 0 <= value <= 1 for value in (baseline, historical_utility, baseline_quality, quality_share)):
        raise ValueError("Adaptive utilities must be finite and normalized.")
    with localcontext() as arithmetic:
        arithmetic.prec, arithmetic.rounding = PRECISION, ROUND_HALF_EVEN
        raw = policy.weight * quality_share * (historical_utility - baseline_quality)
        capped = max(-policy.maximum_adjustment, min(policy.maximum_adjustment, raw))
        result = min(Decimal(1), max(Decimal(0), baseline + capped)).quantize(SCORE_UNIT)
        return result - baseline, result


@observed("routing.adaptive", lambda value: "changed" if any(item.adjustment for item in value[1]) else "retained")
def rerank(baseline: Ranking, policy: AdaptivePolicy, context: Context, evidence: Evidence, *,
           experimental_synthetic: bool = False) -> tuple[Ranking, tuple[Adjustment, ...]]:
    if evidence.origin != ("synthetic" if experimental_synthetic else "live"):
        raise ValueError("Adaptive evidence provenance is incompatible.")
    if baseline.status in ("blocked", "unavailable"):
        return baseline, ()
    matches = _match(evidence, context, policy) if policy.enabled and evidence.available else {}
    adjustments, candidates = [], []
    for candidate in baseline.candidates:
        if candidate.status != "ranked" or candidate.score is None:
            candidates.append(candidate)
            continue
        item = _adjust(candidate, policy, context, evidence, matches)
        candidates.append(candidate.model_copy(update={"score": item.score}))
        adjustments.append(item)
    if policy.enabled and policy.missing == "require_evidence" and (
        not adjustments or any(row.support != "compatible" for row in adjustments)
    ):
        return baseline.model_copy(update={"status": "unavailable", "selected": None,
                                           "reason_codes": ("adaptive_evidence_required",)}), tuple(adjustments)
    if not any(row.adjustment for row in adjustments):
        return baseline, tuple(adjustments)
    return order_ranked(baseline, tuple(candidates)), tuple(adjustments)


def _adjust(candidate: RankedCandidate, policy: AdaptivePolicy, context: Context, evidence: Evidence,
            matches: dict[ModelIdentity, list]) -> Adjustment:
    identity, score = candidate.eligibility.identity, candidate.score
    assert score is not None
    initial = Adjustment(identity=identity, baseline=score, adjustment=Decimal(0), score=score, support="insufficient")
    if not policy.enabled:
        return initial.model_copy(update={"support": "disabled"})
    if not evidence.available:
        return initial.model_copy(update={"support": "unavailable"})
    if context.task == "unknown" or context.complexity == "unknown":
        return initial.model_copy(update={"support": "unknown_context"})
    if evidence.origin == "live" and identity.revision is None and not policy.allow_unversioned_live:
        return initial.model_copy(update={"support": "unversioned"})

    cutoff, freshness = context.cutoff, context.cutoff - timedelta(hours=policy.freshness_hours)
    metric = policy.metric
    objective = next((row for row in candidate.objectives if row.objective == "quality" and row.utility is not None
                      and row.weight and row.quality_method == metric.prediction_method), None)
    if objective is None or objective.utility is None:
        return initial.model_copy(update={"support": "incompatible_objective"})
    with localcontext() as arithmetic:
        arithmetic.prec, arithmetic.rounding = PRECISION, ROUND_HALF_EVEN
        share = objective.weight / sum((row.weight for row in candidate.objectives), Decimal(0))
    pools: dict[str, list] = {"task_complexity": [], "deployment": []}
    for feature, anchor, source, item in matches.get(identity, ()):
        if _control(source) != _control(candidate.eligibility):
            continue
        # Old evidence records capability requirements, not the numeric
        # temperature or stop strings. Those requests cannot be compared.
        if {Cap.TEMPERATURE, Cap.STOP_SEQUENCES}.intersection(source.explicit_capabilities):
            continue
        relevant = feature.task == context.task and feature.complexity == context.complexity
        if relevant:
            pools["task_complexity"].append((anchor, item))
        if policy.hierarchy == "task_then_deployment" and feature.task != "unknown" and feature.complexity != "unknown":
            pools["deployment"].append((anchor, item))
    for name, attempts in pools.items():
        if name == "deployment" and policy.hierarchy != "task_then_deployment":
            break
        if name == "deployment" and not attempts:
            break
        labels: dict[UUID, set[bool]] = defaultdict(set)
        fresh = [(a, row) for a, row in attempts if a.finalized_at and a.finalized_at >= freshness]
        for anchor, item in fresh:
            if (item.answer != anchor.id or item.delivered is None or item.receipt_at is None or item.receipt_at >= cutoff
                    or not item.complete or anchor.reported_model != identity.native_model
                    or anchor.status != "completed" or anchor.response_outcome != "completed"):
                continue
            for record in item.assessments:
                local = record.decision.local
                if (local is None or local.reference != "provided" or record.available_at >= cutoff
                        or record.available_at < freshness):
                    continue
                for point in quality_points(record):
                    if (point.attempt == anchor.id and point.method == "deterministic" and point.passed is not None
                            and point.provenance == ("synthetic_fixture" if evidence.origin == "synthetic" else "authorized_observation")
                            and point.scale == (0, 1)
                            and (point.metric, point.evaluator, point.rubric, point.reference, point.population)
                            == (metric.metric, metric.evaluator, metric.rubric, metric.reference, metric.population)):
                        labels[anchor.id].add(point.passed)
        unique = {key: next(iter(values)) for key, values in labels.items() if len(values) == 1}
        operational = [a for a, _ in fresh if a.status != "ambiguous"]
        count = len(unique)
        coverage = initial.model_copy(update={
            "cohort": name, "eligible": len(attempts), "measured": count, "stale": len(attempts)-len(fresh),
            "operational": len(operational), "successful": sum(a.response_outcome == "completed" for a in operational),
            "known_cost": sum(a.complete_usd is not None and a.cost_available_at is not None
                              and a.cost_available_at < cutoff for a in operational),
            "latency_samples": sum(a.adapter_ms is not None for a in operational) if context.mode == "unary" else 0,
        })
        point = proportion(sum(unique.values()), count)
        if count >= policy.minimum and point.wilson95 is not None:
            conservative = Decimal(str(point.wilson95[0]))
            history_utility = utility("quality", conservative, objective.lower, objective.upper)
            change, value = blend(score, history_utility, policy, baseline_quality=objective.utility, quality_share=share)
            return coverage.model_copy(update={"support": "compatible", "adjustment": change, "score": value,
                                               "conservative": conservative, "sources": tuple(sorted(unique)),
                                               "baseline_quality_utility": objective.utility,
                                               "historical_quality_utility": history_utility, "quality_share": share})
        initial = coverage
    return initial
