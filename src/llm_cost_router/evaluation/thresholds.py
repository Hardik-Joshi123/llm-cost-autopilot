"""Observed quality gates with exact method, rubric and metric compatibility."""

from decimal import Decimal
from hashlib import sha256
import json
from typing import Annotated, Literal, Self, get_args

from pydantic import BeforeValidator, Field, model_validator

from llm_cost_router.evaluation.contracts import EvaluationSummary, Frozen, Identifier, Normalization, Versioned
from llm_cost_router.evaluation.judge import JUDGE_METHOD, DimensionName, JudgeAssessment
from llm_cost_router.evaluation.registry import LOCAL_EVALUATOR
from llm_cost_router.evaluation.specifications import RULES
from llm_cost_router.observability.telemetry import observed


def _decimal(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
        raise ValueError("Use an exact decimal string or integer.")
    if isinstance(value, str) and len(value) > 48:
        raise ValueError("Policy decimal exceeds its precision limit.")
    try:
        result = Decimal(value)
    except ArithmeticError:
        raise ValueError("Invalid policy decimal.") from None
    if not result.is_finite() or abs(int(result.as_tuple().exponent)) > 40 or abs(result) > 1_000_000:
        raise ValueError("Policy decimal exceeds its limits.")
    return result


Exact = Annotated[Decimal, BeforeValidator(_decimal), Field(allow_inf_nan=False)]
State = Literal["passed", "failed", "indeterminate", "not_evaluated", "not_applicable"]


def _canonical(value: object) -> object:
    if isinstance(value, Decimal):
        if not value:
            return "0"
        text = format(value, "f")
        return text.rstrip("0").rstrip(".") if "." in text else text
    if isinstance(value, dict):
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


def fingerprint(policy: Frozen) -> str:
    data = json.dumps(_canonical(policy.model_dump()), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(data.encode()).hexdigest()


class Requirement(Frozen):
    id: Identifier
    method: Versioned
    rubric: Versioned
    metric: Versioned
    comparison: Literal["minimum_score", "maximum_error", "must_pass"]
    limit: Exact | None = None
    required: bool = True
    normalization: Normalization = Normalization()

    @model_validator(mode="after")
    def compatible(self) -> Self:
        judge = self.method == JUDGE_METHOD
        if judge:
            if self.metric.id not in get_args(DimensionName) or self.comparison != "minimum_score":
                raise ValueError("Judge requirements use a versioned ordinal dimension.")
        elif self.method != LOCAL_EVALUATOR.identity or self.metric.id not in RULES or self.metric.id in ("semantic", "functional"):
            raise ValueError("Unknown or unsupported local evaluation methodology.")
        if self.metric.version != "1":
            raise ValueError("Unsupported metric version.")
        if self.comparison == "must_pass":
            if self.limit is not None or self.metric.id in ("rouge_l", "token_f1"):
                raise ValueError("Only metrics with explicit pass evidence allow must_pass.")
        elif self.limit is None:
            raise ValueError("A numeric condition requires an explicit threshold.")
        elif self.comparison == "maximum_error":
            if self.metric.id != "numeric" or self.limit < 0:
                raise ValueError("Maximum error requires a nonnegative numeric error threshold.")
        elif not (1 if judge else 0) <= self.limit <= (5 if judge else 1):
            raise ValueError("Threshold is outside its declared score scale.")
        return self


class ThresholdPolicy(Versioned):
    schema_version: Literal["observed-threshold-v1"] = "observed-threshold-v1"
    requirements: Annotated[tuple[Requirement, ...], Field(min_length=1, max_length=12)]
    partial: Literal["use_measured", "require_complete"] = "use_measured"
    missing: Literal["indeterminate"] = "indeterminate"

    @model_validator(mode="after")
    def valid_requirements(self) -> Self:
        if len({row.id for row in self.requirements}) != len(self.requirements) or not any(row.required for row in self.requirements):
            raise ValueError("Threshold requirements must be unique and include a required check.")
        return self

    @property
    def fingerprint(self) -> str:
        return fingerprint(self)


class RequirementResult(Frozen):
    id: Identifier
    method: Versioned
    rubric: Versioned
    metric: Versioned
    required: bool
    comparison: Literal["minimum_score", "maximum_error", "must_pass"]
    limit: Exact | None
    state: Literal["passed", "failed", "missing", "incompatible"]
    reason: Identifier
    observed: Decimal | None = None
    observed_pass: bool | None = None


class QualityDecision(Frozen):
    status: State
    policy: Versioned | None = None
    fingerprint: str | None = None
    requirements: tuple[RequirementResult, ...] = ()
    reason: Identifier
    conflicting_requirements: bool = False


def _measurement(
    requirement: Requirement, local: EvaluationSummary | None, judge: JudgeAssessment | None, allow_partial: bool,
) -> tuple[Decimal | None, bool | None, str]:
    if requirement.method == JUDGE_METHOD:
        if judge is None:
            return None, None, "method_missing"
        if judge.evaluator != requirement.method or judge.rubric != requirement.rubric or judge.scale != (1, 5):
            return None, None, "method_or_rubric_incompatible"
        if judge.status != "evaluated":
            return None, None, "evaluation_unavailable"
        for score in judge.scores:
            if score.dimension == requirement.metric.id:
                return Decimal(score.score), None, "measurement_available"
    else:
        if local is None:
            return None, None, "method_missing"
        if local.evaluator != requirement.method or local.rubric != requirement.rubric:
            return None, None, "method_or_rubric_incompatible"
        if local.status == "partial" and not allow_partial:
            return None, None, "partial_evaluation_disallowed"
        for item in local.metrics:
            if item.metric.id != requirement.metric.id:
                continue
            if item.metric != requirement.metric or item.normalization != requirement.normalization:
                return None, None, "metric_semantics_incompatible"
            if item.status != "evaluated":
                return None, None, "evaluation_unavailable"
            if requirement.comparison == "must_pass":
                return None, item.passed, "measurement_available"
            if requirement.comparison == "maximum_error":
                if item.unit != "absolute_error" or item.direction != "lower":
                    return None, None, "metric_semantics_incompatible"
                return item.raw_value, item.passed, "measurement_available"
            return item.score, item.passed, "measurement_available"
    return None, None, "metric_missing"


@observed("quality.threshold", lambda value: value.status)
def decide_quality(
    policy: ThresholdPolicy | None, *, local: EvaluationSummary | None = None, judge: JudgeAssessment | None = None,
    requested: bool = True, applicable: bool = True,
) -> QualityDecision:
    if not applicable or policy is None:
        return QualityDecision(status="not_applicable", reason="threshold_not_applicable")
    identity = Versioned(id=policy.id, version=policy.version)
    if not requested:
        return QualityDecision(status="not_evaluated", policy=identity, fingerprint=policy.fingerprint, reason="verification_not_selected")
    checks = []
    for condition in policy.requirements:
        value, answer_passed, reason = _measurement(condition, local, judge, policy.partial == "use_measured")
        if condition.comparison == "must_pass":
            passes = answer_passed
        elif value is not None and condition.limit is not None:
            passes = value <= condition.limit if condition.comparison == "maximum_error" else value >= condition.limit
        else:
            passes = None
        state = ("incompatible" if reason.endswith("incompatible") else "missing") if passes is None else (
            "passed" if passes else "failed"
        )
        checks.append(RequirementResult(
            id=condition.id, method=condition.method, rubric=condition.rubric, metric=condition.metric,
            required=condition.required, comparison=condition.comparison, limit=condition.limit, state=state,
            reason=reason if passes is None else "threshold_satisfied" if passes else "threshold_not_satisfied",
            observed=value, observed_pass=answer_passed,
        ))
    required = [row for row in checks if row.required]
    failed = any(row.state == "failed" for row in required)
    state = "failed" if failed else "passed" if all(row.state == "passed" for row in required) else "indeterminate"
    reasons = {"failed": "required_observed_check_failed", "passed": "all_required_checks_satisfied", "indeterminate": "required_evidence_missing"}
    return QualityDecision(
        status=state, policy=identity, fingerprint=policy.fingerprint, requirements=tuple(checks), reason=reasons[state],
        conflicting_requirements=any(row.state == "failed" for row in checks) and any(row.state == "passed" for row in checks),
    )
