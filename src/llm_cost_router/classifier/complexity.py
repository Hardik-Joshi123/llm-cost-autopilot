"""Versioned, bounded heuristic effort scoring with inspectable contributions."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_cost_router.classifier.categorization import TaskCategory
from llm_cost_router.classifier.request_features import RequestFeatures

Dimension = Literal["input", "reasoning", "technical", "output", "context"]
Level = Literal["low", "medium", "high", "unknown"]
Uncertainty = Literal["ambiguous_task", "incomplete_features", "missing_context"]
Reason = Literal[
    "large_input_context", "explicit_proof", "mathematical_operation", "analytical_operation", "comparison_operation",
    "multi_step_reasoning", "interacting_constraints", "technical_operation", "technical_depth",
    "multiple_deliverables", "structured_output", "detailed_output", "context_dependent_request",
]
Feature = Literal[
    "characters", "signals", "task_categories", "stepwise", "interacting_constraints", "technical_depth", "directive_count",
    "output_formats", "detailed_output", "context_reference",
]
Threshold = Annotated[int, Field(strict=True, ge=1, le=100)]


class ComplexityPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal["heuristic-effort-v1"] = "heuristic-effort-v1"
    medium_at: Threshold = 12
    high_at: Threshold = 34

    @model_validator(mode="after")
    def ordered_thresholds(self) -> Self:
        if self.medium_at >= self.high_at:
            raise ValueError("Complexity thresholds must be strictly increasing.")
        return self


DEFAULT_POLICY = ComplexityPolicy()


class Contribution(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    dimension: Dimension
    reason: Reason
    feature: Feature
    points: Annotated[int, Field(strict=True, gt=0, le=100)]


class ComponentScores(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    input: int
    reasoning: int
    technical: int
    output: int
    context: int


class ComplexityResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    policy: ComplexityPolicy
    contributions: tuple[Contribution, ...]
    uncertainty: tuple[Uncertainty, ...]
    raw_score: Annotated[int, Field(strict=True, ge=0)]
    score: Annotated[int, Field(strict=True, ge=0, le=100)] | None
    level: Level
    components: ComponentScores


def analyze_complexity(
    features: RequestFeatures, task: TaskCategory, policy: ComplexityPolicy = DEFAULT_POLICY,
) -> ComplexityResult:
    contributions: list[Contribution] = []
    uncertainty: list[Uncertainty] = []

    def add(dimension: Dimension, reason: Reason, feature: Feature, points: int) -> None:
        if points:
            contributions.append(Contribution(dimension=dimension, reason=reason, feature=feature, points=points))

    add("input", "large_input_context", "characters", 4 * sum(features.characters >= size for size in (2000, 16000, 64000)))
    categories = (task.primary, *task.secondary)
    if "proof" in features.signals:
        add("reasoning", "explicit_proof", "signals", 22)
    elif "reasoning" in categories:
        add("reasoning", "analytical_operation", "task_categories", 10)
    elif "comparison" in categories:
        add("reasoning", "comparison_operation", "task_categories", 6)
    elif "mathematics" in categories:
        add("reasoning", "mathematical_operation", "task_categories", 2)
    if features.stepwise:
        add("reasoning", "multi_step_reasoning", "stepwise", 16)
    if features.interacting_constraints:
        add("reasoning", "interacting_constraints", "interacting_constraints", 12)

    technical = bool({"planning_design", "code_generation", "code_analysis"}.intersection(categories))
    if technical:
        add("technical", "technical_operation", "task_categories", 10 if "planning_design" in categories else 8)
    if features.technical_depth and (technical or "reasoning" in categories or "proof" in features.signals):
        add("technical", "technical_depth", "technical_depth", 12)

    if not features.alternatives:
        add("output", "multiple_deliverables", "directive_count", 5 * max(0, features.directive_count - 1))
    if features.output_formats:
        add("output", "structured_output", "output_formats", 4 if {"json", "table"}.intersection(features.output_formats) else 2)
    if features.detailed_output:
        add("output", "detailed_output", "detailed_output", 5)

    if features.context_reference:
        if features.has_prior_context:
            add("context", "context_dependent_request", "context_reference", 5)
        else:
            uncertainty.append("missing_context")
    if task.ambiguous:
        uncertainty.append("ambiguous_task")
    if features.limitations:
        uncertainty.append("incomplete_features")

    totals: dict[Dimension, int] = dict.fromkeys(("input", "reasoning", "technical", "output", "context"), 0)
    for item in contributions:
        totals[item.dimension] += item.points
    raw = sum(totals.values())
    score = min(raw, 100) if task.primary != "unknown" else None
    level: Level = "unknown"
    if score is not None:
        level = "high" if score >= policy.high_at else "medium" if score >= policy.medium_at else "low"
    return ComplexityResult(
        policy=policy, contributions=tuple(contributions), uncertainty=tuple(uncertainty),
        raw_score=raw, score=score, level=level,
        components=ComponentScores(
            input=totals["input"], reasoning=totals["reasoning"], technical=totals["technical"],
            output=totals["output"], context=totals["context"],
        ),
    )
