"""Conservative score forecasts under one compatible evaluation method."""

from datetime import datetime
from typing import Literal

from llm_cost_router.classifier.categorization import Category
from llm_cost_router.router.eligibility import ModelIdentity
from llm_cost_router.router.prediction_evidence import (
    Cohort, EvidenceCoverage, Finite, Frozen, MIN_SAMPLES, Mode, QualityMethod, QualityObservation,
    coverage_limits, recent, select_segment, size_band,
)


class QualityPrediction(Frozen):
    version: Literal["candidate-quality-v1"] = "candidate-quality-v1"
    identity: ModelIdentity
    mode: Mode
    status: Literal["historical", "synthetic", "unknown"]
    method: Literal["recent_compatible_score_median"] | None = None
    evaluation: QualityMethod | None = None
    score: Finite | None = None
    evidence: EvidenceCoverage
    limitations: tuple[str, ...]


def predict_quality(
    identity: ModelIdentity, mode: Mode, cohort: Cohort, *, at: datetime, task: Category | None = None,
    input_estimate: int | None = None, expected_method: QualityMethod | None = None,
) -> QualityPrediction:
    cohort.require_scope(identity, mode)
    rows, counts = recent(cohort, (row for row in cohort.records if isinstance(row, QualityObservation)), at)
    limitations = []
    identified = tuple(row for row in rows if row.method and row.method.evaluator and row.method.reference)
    if len(identified) < len(rows):
        limitations.append("evaluation_identity_unavailable")
    usable = tuple(row for row in identified if row.outcome == "completed" and row.score is not None
                   and (expected_method is None or row.method == expected_method))
    if expected_method is not None and any(row.method != expected_method for row in identified):
        limitations.append("other_evaluation_methods_excluded")
    counts = counts.model_copy(update={"missing_values": sum(row.score is None for row in rows),
                                      "filtered": len(rows) - len(usable)})
    sample, counts = select_segment(usable, counts, task, size_band(input_estimate))
    methods = {row.method for row in sample if row.method is not None}
    if len(methods) > 1:
        return QualityPrediction(identity=identity, mode=mode, status="unknown", evidence=counts,
                                 limitations=(*limitations, "incompatible_evaluation_methods"))
    evaluator = next(iter(methods), expected_method)
    limitations.extend(coverage_limits(counts))
    if evaluator is not None:
        if evaluator.selection == "selective":
            limitations.append("selective_verification_population")
        elif evaluator.selection == "unknown":
            limitations.append("evaluation_selection_unknown")
    if len(sample) < MIN_SAMPLES:
        return QualityPrediction(identity=identity, mode=mode, status="unknown", evaluation=evaluator, evidence=counts,
                                 limitations=tuple(limitations))
    values = sorted(row.score for row in sample if row.score is not None)
    n = len(values)
    score = values[n // 2] if n % 2 else values[n // 2 - 1] / 2 + values[n // 2] / 2
    if identity.revision is None:
        limitations.append("unversioned_native_identity")
    return QualityPrediction(
        identity=identity, mode=mode, status="synthetic" if counts.origin == "synthetic" else "historical",
        method="recent_compatible_score_median", evaluation=evaluator, score=score, evidence=counts,
        limitations=tuple(limitations),
    )
