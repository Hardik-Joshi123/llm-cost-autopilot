"""Recent same-model latency estimates with measurement-specific scopes."""

from datetime import datetime
from math import ceil
from typing import Literal

from llm_cost_router.classifier.categorization import Category
from llm_cost_router.router.eligibility import ModelIdentity
from llm_cost_router.router.prediction_evidence import (
    Cohort, Duration, EvidenceCoverage, Frozen, LatencyObservation, LatencyTarget, MIN_P95, MIN_SAMPLES, Mode,
    coverage_limits, recent, select_segment, size_band,
)


class LatencyPrediction(Frozen):
    version: Literal["candidate-latency-v1"] = "candidate-latency-v1"
    identity: ModelIdentity
    mode: Mode
    target: LatencyTarget
    unit: Literal["ms"] = "ms"
    status: Literal["historical", "synthetic", "unknown", "unsupported"]
    method: Literal["recent_completed_median"] | None = None
    median_ms: Duration | None = None
    empirical_p95_ms: Duration | None = None
    evidence: EvidenceCoverage
    limitations: tuple[str, ...]


def predict_latency(
    identity: ModelIdentity, mode: Mode, target: LatencyTarget, cohort: Cohort, *,
    at: datetime, input_estimate: int | None = None, task: Category | None = None,
) -> LatencyPrediction:
    cohort.require_scope(identity, mode)
    records, counts = recent(cohort, (row for row in cohort.records if isinstance(row, LatencyObservation)
                                      and row.target == target), at)
    if mode == "unary" and target in ("first_delta", "stream_completion"):
        return LatencyPrediction(identity=identity, mode=mode, target=target, status="unsupported", evidence=counts,
                                 limitations=("stream_measurement_requires_streaming",))
    usable = tuple(row for row in records if row.outcome == "completed" and row.milliseconds is not None)
    counts = counts.model_copy(update={"missing_values": sum(row.milliseconds is None for row in records),
                                      "filtered": len(records) - len(usable)})
    sample, counts = select_segment(usable, counts, task, size_band(input_estimate))
    limitations = list(coverage_limits(counts))
    if len(sample) < MIN_SAMPLES:
        if target == "first_delta" and not usable:
            limitations.append("first_delta_unobserved")
        return LatencyPrediction(identity=identity, mode=mode, target=target, status="unknown", evidence=counts,
                                 limitations=tuple(limitations))
    values = sorted(row.milliseconds for row in sample if row.milliseconds is not None)
    n = len(values)
    middle = values[n // 2] if n % 2 else values[n // 2 - 1] / 2 + values[n // 2] / 2
    percentile = values[ceil(0.95 * n) - 1] if n >= MIN_P95 else None
    if percentile is None:
        limitations.append("insufficient_samples_for_p95")
    if identity.revision is None:
        limitations.append("unversioned_native_identity")
    return LatencyPrediction(
        identity=identity, mode=mode, target=target, status="synthetic" if counts.origin == "synthetic" else "historical",
        method="recent_completed_median", median_ms=middle, empirical_p95_ms=percentile, evidence=counts,
        limitations=tuple(limitations),
    )
