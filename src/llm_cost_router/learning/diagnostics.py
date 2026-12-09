"""Explain historical decisions using only their frozen decision and linked outcomes."""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, TypedDict
from uuid import UUID

from llm_cost_router.learning.history import Attempt, QualityPoint, RequestHistory, quality_points
from llm_cost_router.learning.stats import Residuals, residuals
from llm_cost_router.router.policy import Objective
from llm_cost_router.router.ranking import ObjectiveTrace, RankedCandidate


def _same_price_conditions(trace: ObjectiveTrace, original: Attempt) -> bool:
    expected, observed = trace.price_conditions, original.price_context
    return (expected is not None and observed is not None
            and expected.model_dump(exclude={"prompt_tokens"}) == observed.model_dump(exclude={"prompt_tokens"}))


@dataclass(frozen=True)
class Finding:
    code: str
    severity: Literal["information", "review", "constraint"]
    evidence: Literal["recorded", "matched", "unavailable"]


@dataclass(frozen=True)
class Prediction:
    objective: Objective
    predicted: Decimal | None
    actual: Decimal | None
    matching: str
    corrected: bool = False


@dataclass(frozen=True)
class Diagnostic:
    request: UUID
    original: UUID | None
    delivered: UUID | None
    decision: UUID | None
    policy: str | None
    disposition: str
    findings: tuple[Finding, ...]
    predictions: tuple[Prediction, ...]
    alternatives: tuple[UUID, ...]
    unavailable_alternatives: int
    task: str
    provider_model: tuple[str, str] | None
    hold_to_actual: tuple[Decimal | None, Decimal | None]
    version: str = "routing-diagnostics-v1"


def _compatible(trace: ObjectiveTrace, point: QualityPoint) -> bool:
    method = trace.quality_method
    return bool(method and method.method == f"{point.method}:{point.metric}" and method.evaluator == point.evaluator
                and method.reference == f"{point.rubric}:{point.reference}"
                and (method.scale_min, method.scale_max) == point.scale and method.selection == point.population
                and point.score is not None)


def _matches(a: QualityPoint, b: QualityPoint) -> bool:
    return (
        a.method, a.metric, a.evaluator, a.rubric, a.reference, a.population, a.scale, a.provenance,
    ) == (
        b.method, b.metric, b.evaluator, b.rubric, b.reference, b.population, b.scale, b.provenance,
    )


def comparisons(
    candidate: RankedCandidate, original: Attempt | None, *, adapter_latency: bool, points: tuple[QualityPoint, ...],
) -> tuple[Prediction, ...]:
    matches = []
    identical = bool(original and (original.provider, original.model, original.reported_model)
                     == (candidate.eligibility.identity.provider, candidate.eligibility.identity.native_model,
                         candidate.eligibility.identity.native_model))
    for trace in candidate.objectives:
        actual: Decimal | None = None
        reason, corrected = "prediction_unavailable" if trace.value is None else "observation_missing", False
        if trace.value is not None and original and not identical:
            reason = "model_identity_incompatible"
        if trace.value is not None and original and identical:
            if trace.objective == "cost":
                if (trace.price_id and trace.price_id == original.price_id
                        and original.price_revision == candidate.eligibility.identity.revision
                        and _same_price_conditions(trace, original)
                        and trace.cost_scope == "foreground_generation_supported_token_charges"
                        and trace.output_basis == "expected"):
                    actual, corrected = original.complete_usd, bool(original.corrected_at)
                else:
                    reason = "price_scope_or_scenario_incompatible"
            elif trace.objective == "latency":
                if adapter_latency and original.adapter_ms is not None:
                    actual = Decimal(str(original.adapter_ms))
                elif not adapter_latency:
                    reason = "latency_target_incompatible"
            else:
                compatible = [point for point in points if point.attempt == original.id and _compatible(trace, point)]
                if len(compatible) == 1:
                    actual = compatible[0].score
                elif any(point.attempt == original.id for point in points):
                    reason = "quality_method_incompatible"
        matches.append(Prediction(trace.objective, trace.value, actual, "matched" if actual is not None else reason, corrected))
    return tuple(matches)


def diagnose(history: RequestHistory) -> Diagnostic:
    decision, budget = history.decision, history.finance
    ranking = decision.ranking if decision else None
    original_id = decision.attempt_id if decision else None
    if budget and original_id is None:
        original_id = budget.get("attempt")
    bound = {row.id: row for row in history.attempts}
    original = bound.get(original_id) if original_id else None
    delivered = history.delivered
    points = tuple(point for record in history.assessments for point in quality_points(record))
    findings = []
    selected = decision.execution_target if decision else None
    candidate = next((r for r in ranking.candidates if selected and r.eligibility.identity == selected.identity), None) if ranking else None
    predictions = comparisons(candidate, original, adapter_latency=bool(ranking and ranking.policy.latency_target == "adapter_completion"
                                                                         and history.features.mode == "unary"),
                              points=points) if candidate else ()
    if original is None and not history.financial_denial:
        findings.append(Finding("unbound_original", "information", "unavailable"))
    if decision is None:
        findings.append(Finding("decision_evidence_missing", "information", "unavailable"))
    if history.financial_denial or budget and budget.get("result") == "denied":
        findings.append(Finding("financial_denial", "information", "recorded"))
        if budget:
            payload = budget.get("evidence", {})
            candidates = payload.get("candidates", [])
            if any(r.get("reason") == "fits_snapshot" for r in candidates) and budget.get("reason") == "capacity_unavailable":
                findings.append(Finding("stale_budget_snapshot", "review", "recorded"))
    if original and original.status in ("provider_failure", "timeout"):
        findings.append(Finding("operational_provider_failure", "information", "recorded"))
    if original and original.status == "timeout":
        code = "provider_timeout" if original.timeout_boundary == "sdk" else "deadline_or_timeout"
        findings.append(Finding(code, "information", "recorded"))
    if original and original.status in ("provider_failure", "timeout", "incomplete") and candidate and candidate.status == "ranked":
        findings.append(Finding("valid_decision_unfavorable_outcome", "information", "recorded"))
    for prediction in predictions:
        if prediction.actual is not None and prediction.predicted is not None and prediction.actual != prediction.predicted:
            direction = "underestimate" if prediction.actual > prediction.predicted else "overestimate"
            findings.append(Finding(f"{prediction.objective}_{direction}", "review", "matched"))
        elif prediction.matching == "quality_method_incompatible":
            findings.append(Finding("incompatible_quality_evidence", "information", "recorded"))
    if ranking and any(check.objective == "quality" and check.state == "failed"
                       for row in ranking.candidates for check in row.constraints):
        findings.append(Finding("predicted_quality_shortfall", "information", "recorded"))
    if original and any(r.decision.foreground_attempt == original.id and r.decision.required and r.decision.quality.status == "failed"
                        for r in history.assessments):
        findings.append(Finding("verified_quality_shortfall", "constraint", "recorded"))
    if candidate and any(check.state == "failed" for check in candidate.constraints):
        findings.append(Finding("executed_despite_failed_constraint", "constraint", "recorded"))
    eligible = {(r.eligibility.identity.provider, r.eligibility.identity.native_model)
                for r in ranking.candidates if r.status == "ranked" and selected
                and r.eligibility.identity != selected.identity} if ranking else set()
    alternatives = tuple(a.id for a in history.attempts if original and a.id != original.id
                         and (a.provider, a.model) in eligible
                         and a.purpose in ("fallback", "escalation") and (a.provider, a.model) != (original.provider, original.model)
                         and a.status == "completed" and a.response_outcome == "completed" and a.reported_model == a.model
                         and any(p.attempt == original.id and q.attempt == a.id and _matches(p, q)
                                 for p in points for q in points if p.passed is not None or p.score is not None))
    alternatives = tuple(dict.fromkeys(alternatives))
    alternative_models = {(bound[a].provider, bound[a].model) for a in alternatives}
    missing = len(eligible - alternative_models)
    if missing:
        findings.append(Finding("counterfactual_unsupported", "information", "unavailable"))
    return Diagnostic(
        history.features.request, original_id, delivered.id if delivered else None, decision.id if decision else None,
        ranking.fingerprint if ranking else None, ranking.status if ranking else "unavailable",
        tuple(findings), predictions, alternatives, missing, history.features.task,
        (original.provider, original.model) if original else None,
        (original.reserved_usd, original.complete_usd) if original else (None, None),
    )


class DiagnosticSummary(TypedDict):
    decisions: int
    requests: int
    findings: dict[str, int]
    residuals: dict[str, Residuals]
    known_alternatives: int
    unsupported_alternatives: int
    hold_to_actual: Residuals


def summarize(rows: tuple[Diagnostic, ...]) -> DiagnosticSummary:
    return {
        "decisions": sum(row.decision is not None for row in rows), "requests": len(rows),
        "findings": dict(Counter(f.code for row in rows for f in row.findings)),
        "residuals": {objective: residuals([(p.predicted, p.actual) for row in rows for p in row.predictions
                                           if p.objective == objective]) for objective in ("cost", "latency", "quality")},
        "known_alternatives": sum(len(row.alternatives) for row in rows),
        "unsupported_alternatives": sum(row.unavailable_alternatives for row in rows),
        "hold_to_actual": residuals([row.hold_to_actual for row in rows if row.original is not None]),
    }
