"""Deterministic, complete-objective ranking over trusted B10 profiles."""

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from collections.abc import Callable
from typing import Literal

from llm_cost_router.cost.pricing import PricingContext
from llm_cost_router.router.cost_prediction import CostPrediction
from llm_cost_router.router.eligibility import Eligibility, ModelIdentity
from llm_cost_router.router.latency_prediction import LatencyPrediction
from llm_cost_router.router.policy import OBJECTIVES, Objective, RoutingPolicy
from llm_cost_router.router.prediction_evidence import EvidenceCoverage, Frozen, Mode, QualityMethod
from llm_cost_router.router.profiles import CandidateProfile, CandidateProfiles
from llm_cost_router.router.quality_prediction import QualityPrediction
from llm_cost_router.observability.telemetry import observed

MAX_CANDIDATES = 32
PRECISION = 40
SCORE_UNIT = Decimal("0.000000000001")

Reason = Literal[
    "hard_incompatibility", "required_capability_unverified", "provider_configuration_missing",
    "live_availability_unverified", "context_uncertainty_disallowed", "compatibility_unverified",
    "candidate_not_allowlisted", "candidate_denied", "mandatory_threshold_unavailable", "mandatory_threshold_failed",
    "missing_objectives", "highest_policy_utility", "stable_identity_tie_break", "legacy_cold_start_selection",
    "no_permissible_candidate", "profiles_unavailable",
    "budget_policy_excluded",
    "adaptive_evidence_required",
]
Unavailable = Literal[
    "prediction_unavailable", "currency_or_scope_incompatible", "scenario_disallowed", "synthetic_disallowed",
    "insufficient_history", "latency_target_incompatible", "quality_method_incompatible", "identity_mismatch",
]


class ObjectiveTrace(Frozen):
    objective: Objective
    unit: Literal["USD", "ms", "method_score"]
    value: Decimal | None = None
    unavailable: Unavailable | None = None
    method: str | None = None
    price_id: str | None = None
    cache_scenario: Literal["no_cache", "hypothetical_read"] | None = None
    output_basis: str | None = None
    cost_scope: Literal["foreground_generation_supported_token_charges"] | None = None
    price_conditions: PricingContext | None = None
    assumed_input_tokens: int | None = None
    assumed_output_tokens: int | None = None
    quality_method: QualityMethod | None = None
    evidence: EvidenceCoverage | None = None
    evidence_status: str | None = None
    lower: Decimal
    upper: Decimal
    weight: Decimal
    utility: Decimal | None = None
    weighted: Decimal | None = None


class ConstraintCheck(Frozen):
    objective: Objective
    limit: Decimal
    state: Literal["passed", "failed", "unavailable"]


class RankedCandidate(Frozen):
    eligibility: Eligibility
    status: Literal["excluded", "unrankable", "ranked"]
    reasons: tuple[Reason, ...]
    objectives: tuple[ObjectiveTrace, ...]
    constraints: tuple[ConstraintCheck, ...]
    score: Decimal | None = None
    rank: int | None = None


class Selection(Frozen):
    alias: str
    identity: ModelIdentity


class Ranking(Frozen):
    policy: RoutingPolicy
    fingerprint: str
    mode: Mode
    status: Literal["ranked", "cold_start", "blocked", "unavailable"]
    selected: Selection | None
    reason_codes: tuple[Reason, ...]
    candidates: tuple[RankedCandidate, ...]


def utility(objective: Objective, value: Decimal, low: Decimal, high: Decimal) -> Decimal:
    with localcontext() as arithmetic:
        arithmetic.prec = PRECISION
        arithmetic.rounding = ROUND_HALF_EVEN
        numerator = value - low if objective == "quality" else high - value
        return min(Decimal(1), max(Decimal(0), numerator / (high - low)))


def _hard(e: Eligibility, policy: RoutingPolicy) -> tuple[Reason, ...]:
    reasons: list[Reason] = []
    aliases = set(e.aliases)
    if e.state in ("excluded", "ineligible") or e.hard_reasons:
        reasons.append("hard_incompatibility")
    if (set(e.explicit_capabilities) | set(e.default_capabilities)) - set(e.effective_capabilities):
        reasons.append("required_capability_unverified")
    if e.readiness in ("configuration_missing", "adapter_missing") or "provider_configuration_missing" in e.readiness_reasons:
        reasons.append("provider_configuration_missing")
    elif not policy.allow_unverified_availability:
        reasons.append("live_availability_unverified")
    for issue in e.uncertainty:
        if issue.code in ("context_limit_unknown", "context_estimate_missing"):
            if not policy.allow_unknown_context:
                reasons.append("context_uncertainty_disallowed")
        elif issue.code == "estimated_context_pressure":
            if not policy.allow_estimated_context_pressure:
                reasons.append("context_uncertainty_disallowed")
        elif issue.code != "model_capability_unknown":
            reasons.append("compatibility_unverified")
    if policy.allow and not aliases.intersection(policy.allow):
        reasons.append("candidate_not_allowlisted")
    if aliases.intersection(policy.deny):
        reasons.append("candidate_denied")
    return tuple(dict.fromkeys(reasons))


def _trace(item: CandidateProfile, objective: Objective, policy: RoutingPolicy, mode: Mode, synthetic: bool) -> ObjectiveTrace:
    bounds = getattr(policy, objective)
    weight = getattr(policy.weights, objective)
    unit: Literal["USD", "ms", "method_score"]
    value = None
    why: Unavailable | None = None
    method = price_id = output_basis = None
    cache = None
    cost = None
    quality = None
    fact: CostPrediction | LatencyPrediction | QualityPrediction | None
    if objective == "cost":
        unit = "USD"
        cost = item.cost
        fact = cost
        if cost:
            method, price_id, cache, output_basis = cost.output_method, cost.price_record_id, cost.cache_scenario, cost.output_basis
        if cost is None or cost.foreground_estimate is None:
            why = "prediction_unavailable"
        elif cost.currency != policy.currency or cost.scope != "foreground_generation_supported_token_charges":
            why = "currency_or_scope_incompatible"
        elif cost.cache_scenario != "no_cache" or (cost.status == "scenario" and not policy.allow_scenario_cost):
            why = "scenario_disallowed"
        else:
            value = cost.foreground_estimate
    elif objective == "latency":
        unit = "ms"
        timing = next((row for row in item.latency if row.target == policy.latency_target and row.mode == mode), None)
        fact = timing
        if timing is None:
            why = "latency_target_incompatible"
        elif timing.median_ms is None:
            why = "prediction_unavailable"
        else:
            method, value = timing.method, Decimal(str(timing.median_ms))
    else:
        unit = "method_score"
        quality = item.quality
        fact = quality
        if quality is None or quality.score is None:
            why = "prediction_unavailable"
        elif quality.evaluation is None or quality.evaluation != policy.quality_method or quality.mode != mode:
            why = "quality_method_incompatible"
        else:
            method, value = quality.method, Decimal(str(quality.score))
    evidence = fact.evidence if fact is not None else None
    status = fact.status if fact is not None else None
    if value is not None and fact is not None:
        if fact.identity != item.eligibility.identity:
            value, why = None, "identity_mismatch"
        elif status in ("unknown", "unsupported") or not value.is_finite() or (objective != "quality" and value < 0):
            value, why = None, "prediction_unavailable"
        elif not synthetic and (status == "synthetic" or (evidence is not None and evidence.origin == "synthetic")):
            value, why = None, "synthetic_disallowed"
        elif status in ("historical", "synthetic") and (
            evidence is None or evidence.used < policy.minimum_history_samples
        ):
            value, why = None, "insufficient_history"
    return ObjectiveTrace(
        objective=objective, unit=unit, value=value, unavailable=why, method=method,
        price_id=price_id, cache_scenario=cache, output_basis=output_basis, evidence=evidence, evidence_status=status,
        cost_scope=cost.scope if cost else None, price_conditions=cost.price_conditions if cost else None,
        assumed_input_tokens=cost.input_tokens if cost else None,
        assumed_output_tokens=(cost.predicted_output_tokens if cost.predicted_output_tokens is not None
                               else cost.scenario_output_tokens) if cost else None,
        quality_method=quality.evaluation if quality else None,
        lower=bounds.lower, upper=bounds.upper, weight=weight,
    )


def _candidate(item: CandidateProfile, policy: RoutingPolicy, mode: Mode, synthetic: bool) -> RankedCandidate:
    hard = _hard(item.eligibility, policy)
    thresholds = {"cost": policy.max_foreground_cost, "latency": policy.max_latency_ms, "quality": policy.min_quality}
    traces = tuple(_trace(item, key, policy, mode, synthetic) for key in OBJECTIVES
                   if getattr(policy.weights, key) or thresholds[key] is not None)
    checks = []
    for trace in traces:
        limit = thresholds[trace.objective]
        if limit is None:
            continue
        if trace.value is None:
            check: Literal["passed", "failed", "unavailable"] = "unavailable"
        else:
            passed = trace.value >= limit if trace.objective == "quality" else trace.value <= limit
            check = "passed" if passed else "failed"
        checks.append(ConstraintCheck(objective=trace.objective, limit=limit, state=check))
    reasons = list(hard)
    if any(row.state == "unavailable" for row in checks):
        reasons.append("mandatory_threshold_unavailable")
    if any(row.state == "failed" for row in checks):
        reasons.append("mandatory_threshold_failed")
    if reasons:
        return RankedCandidate(eligibility=item.eligibility, status="excluded", reasons=tuple(reasons), objectives=traces,
                               constraints=tuple(checks))
    if any(trace.weight and trace.value is None for trace in traces):
        return RankedCandidate(eligibility=item.eligibility, status="unrankable", reasons=("missing_objectives",),
                               objectives=traces, constraints=tuple(checks))

    scored = []
    for trace in traces:
        if trace.value is not None and trace.weight:
            normalized = utility(trace.objective, trace.value, trace.lower, trace.upper)
            scored.append(trace.model_copy(update={"utility": normalized, "weighted": normalized * trace.weight}))
        else:
            scored.append(trace)
    total = sum((trace.weighted for trace in scored if trace.weighted is not None), Decimal(0))
    score = (total / sum((trace.weight for trace in traces), Decimal(0))).quantize(SCORE_UNIT)
    return RankedCandidate(eligibility=item.eligibility, status="ranked", reasons=(), objectives=tuple(scored),
                           constraints=tuple(checks), score=score)


def _identity(item: RankedCandidate) -> tuple[str, str, str, str]:
    identity = item.eligibility.identity
    return identity.provider, identity.native_model, identity.revision or "", item.eligibility.alias


def order_ranked(baseline: Ranking, candidates: tuple[RankedCandidate, ...]) -> Ranking:
    """Reuse B11 ordering after a bounded adjustment of already-ranked rows."""
    ordered = sorted((row for row in candidates if row.status == "ranked" and row.score is not None),
                     key=lambda row: (-(row.score or Decimal(0)), _identity(row)))
    if not ordered:
        return baseline
    positions = {row.eligibility.identity: index for index, row in enumerate(ordered, 1)}
    best = ordered[0].eligibility
    reasons = ("highest_policy_utility",)
    if len(ordered) > 1 and ordered[0].score == ordered[1].score:
        reasons = (*reasons, "stable_identity_tie_break")
    return baseline.model_copy(update={
        "selected": Selection(alias=best.alias, identity=best.identity), "reason_codes": reasons,
        "candidates": tuple(row.model_copy(update={"rank": positions.get(row.eligibility.identity)}) for row in candidates),
    })


@observed("routing.rank", lambda value: {"ranked": "selected", "blocked": "denied", "unavailable": "unavailable"}.get(value.status, "insufficient"))
def rank_candidates(
    profiles: CandidateProfiles, policy: RoutingPolicy, *, mode: Mode, legacy: Selection,
    experimental_synthetic: bool = False,
    financial_filter: Callable[[RankedCandidate], bool] | None = None,
) -> Ranking:
    fingerprint = policy.fingerprint
    if profiles.status != "available":
        return Ranking(policy=policy, fingerprint=fingerprint, mode=mode, status="unavailable",
                       selected=None, reason_codes=("profiles_unavailable",), candidates=())
    if len(profiles.candidates) > MAX_CANDIDATES or len({p.eligibility.identity for p in profiles.candidates}) != len(profiles.candidates):
        raise ValueError("Invalid candidate population.")
    with localcontext() as arithmetic:
        arithmetic.prec = PRECISION
        arithmetic.rounding = ROUND_HALF_EVEN
        rows = [_candidate(row, policy, mode, experimental_synthetic) for row in profiles.candidates]
        if financial_filter is not None:
            rows = [
                row.model_copy(update={"status": "excluded", "reasons": ("budget_policy_excluded",), "score": None})
                if row.status != "excluded" and not financial_filter(row) else row
                for row in rows
            ]
        ordered = sorted((row for row in rows if row.score is not None),
                         key=lambda row: (-(row.score or Decimal(0)), _identity(row)))
    positions = {row.eligibility.identity: i + 1 for i, row in enumerate(ordered)}
    candidates = tuple(row.model_copy(update={"rank": positions.get(row.eligibility.identity)})
                       for row in sorted(rows, key=_identity))
    if ordered:
        selected = ordered[0].eligibility
        reasons: tuple[Reason, ...] = ("highest_policy_utility",)
        if len(ordered) > 1 and ordered[0].score == ordered[1].score:
            reasons = (*reasons, "stable_identity_tie_break")
        return Ranking(policy=policy, fingerprint=fingerprint, mode=mode, status="ranked",
                       selected=Selection(alias=selected.alias, identity=selected.identity),
                       reason_codes=reasons, candidates=candidates)
    if policy.cold_start == "legacy_compatible" and any(
        row.status == "unrankable" and row.eligibility.identity == legacy.identity and legacy.alias in row.eligibility.aliases
        for row in rows
    ):
        return Ranking(policy=policy, fingerprint=fingerprint, mode=mode, status="cold_start",
                       selected=legacy, reason_codes=("legacy_cold_start_selection",),
                       candidates=candidates)
    return Ranking(policy=policy, fingerprint=fingerprint, mode=mode, status="blocked", selected=None,
                   reason_codes=("no_permissible_candidate",), candidates=candidates)
