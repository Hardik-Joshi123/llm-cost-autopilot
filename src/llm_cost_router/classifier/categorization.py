"""Deterministic task taxonomy for the text gateway."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from llm_cost_router.classifier.request_features import RequestFeatures, Signal

Category = Literal[
    "question_answering", "summarization", "translation", "rewriting", "extraction", "classification", "mathematics",
    "reasoning", "comparison", "code_generation", "code_analysis", "planning_design", "creative_generation", "unknown",
]
CategoryReason = Literal[
    "explicit_operation", "general_question", "multiple_operations", "alternative_operations", "contextual_code",
    "unresolved_reference", "insufficient_evidence", "incomplete_intent",
]
_TASKS: dict[Signal, Category] = {
    "summarize": "summarization", "translate": "translation", "rewrite": "rewriting", "extract": "extraction",
    "classify": "classification", "math": "mathematics", "proof": "mathematics", "compare": "comparison",
    "debug": "code_analysis", "generate_code": "code_generation", "design": "planning_design",
    "create": "creative_generation", "reason": "reasoning",
}


class TaskCategory(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    taxonomy_version: Literal["text-task-v1"] = "text-task-v1"
    method_version: Literal["ordered-operations-v1"] = "ordered-operations-v1"
    primary: Category
    secondary: tuple[Category, ...] = ()
    mixed: bool = False
    ambiguous: bool = False
    reason_codes: tuple[CategoryReason, ...] = ()


def categorize(features: RequestFeatures) -> TaskCategory:
    """Prefer the first explicit operation. A general question is a fallback."""
    categories: dict[Category, None] = {}
    reasons: list[CategoryReason] = []
    for signal in features.signals:
        category = _TASKS.get(signal)
        if signal == "fix_reference" and features.prior_code:
            category = "code_analysis"
        if category is not None:
            categories[category] = None

    if categories:
        reasons.append("explicit_operation")
    elif "question" in features.signals:
        categories["question_answering"] = None
        reasons.append("general_question")
    else:
        categories["unknown"] = None
        reasons.append("insufficient_evidence")

    primary, *secondary = categories
    if features.prior_code and "fix_reference" in features.signals:
        reasons.append("contextual_code")
    unresolved = features.context_reference and not features.has_prior_context
    if unresolved:
        reasons.append("unresolved_reference")
    alternatives = features.alternatives and bool(secondary)
    if secondary:
        reasons.append("alternative_operations" if alternatives else "multiple_operations")
    incomplete = "intent_window" in features.limitations or "missing_current_user" in features.limitations
    if incomplete:
        reasons.append("incomplete_intent")

    return TaskCategory(
        primary=primary, secondary=tuple(secondary), mixed=bool(secondary) and not alternatives,
        ambiguous=primary == "unknown" or alternatives or unresolved or incomplete, reason_codes=tuple(reasons),
    )
