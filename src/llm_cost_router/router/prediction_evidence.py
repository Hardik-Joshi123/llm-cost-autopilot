"""Versioned, data-only evidence for candidate predictions."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal, Self, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_cost_router.classifier.categorization import Category
from llm_cost_router.cost.pricing import Count, PricingContext, UTCDateTime
from llm_cost_router.router.eligibility import ModelIdentity

Origin = Literal["real", "synthetic"]
Mode = Literal["unary", "stream"]
Outcome = Literal["completed", "truncated", "timeout", "cancelled", "failed", "incomplete", "blocked", "unknown"]
SizeBand = Literal["small", "medium", "large"]
LatencyTarget = Literal["adapter_completion", "gateway_foreground", "first_delta", "stream_completion", "verification"]
Identifier = Annotated[str, Field(strict=True, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}$")]
Finite = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Duration = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
HistoryState = Literal["not_configured", "source_unavailable", "loaded", "execution_context_unverified"]
FRESHNESS = timedelta(days=30)
MIN_SAMPLES = 5
MIN_P95 = 20


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Observation(Frozen):
    id: Identifier
    origin: Origin
    identity: ModelIdentity
    observed_at: UTCDateTime
    mode: Mode
    context: PricingContext
    outcome: Outcome
    task: Category | None = None
    input_size: SizeBand | None = None

    @model_validator(mode="after")
    def trusted_execution_context(self) -> Self:
        if self.context.prompt_tokens is not None or not known_execution(self.context, self.identity.provider):
            raise ValueError("Observations require verified execution conditions without final token quantities.")
        return self


class OutputObservation(Observation):
    kind: Literal["output"] = "output"
    # B04 disjoint standard output, not the native total or a response length.
    standard_output_tokens: Count | None = None
    output_control_tokens: Annotated[int, Field(strict=True, gt=0)] | None = None
    censored: bool = False


class LatencyObservation(Observation):
    kind: Literal["latency"] = "latency"
    target: LatencyTarget
    milliseconds: Duration | None = None

    @model_validator(mode="after")
    def streaming_target(self) -> Self:
        if self.mode == "unary" and self.target in ("first_delta", "stream_completion"):
            raise ValueError("Delivery and stream completion require a streaming observation.")
        return self


class QualityMethod(Frozen):
    method: Identifier
    evaluator: Identifier | None = None
    reference: Identifier | None = None
    scale_min: Finite
    scale_max: Finite
    selection: Literal["selective", "documented_all", "unknown"]

    @model_validator(mode="after")
    def ordered_scale(self) -> Self:
        if self.scale_min >= self.scale_max:
            raise ValueError("A quality scale requires an ordered finite range.")
        return self


class QualityObservation(Observation):
    kind: Literal["quality"] = "quality"
    method: QualityMethod | None = None
    score: Finite | None = None

    @model_validator(mode="after")
    def bounded_score(self) -> Self:
        if self.score is not None and self.method is not None and not self.method.scale_min <= self.score <= self.method.scale_max:
            raise ValueError("Observed score lies outside its declared scale.")
        return self


Record = Annotated[OutputObservation | LatencyObservation | QualityObservation, Field(discriminator="kind")]


class EvidenceSnapshot(Frozen):
    version: Literal["prediction-evidence-v1"] = "prediction-evidence-v1"
    origin: Origin
    source: Literal["operator_attested", "deterministic_fixture"]
    records: Annotated[tuple[Record, ...], Field(max_length=4096)]

    @model_validator(mode="after")
    def single_origin(self) -> Self:
        if (self.source == "operator_attested") != (self.origin == "real"):
            raise ValueError("Evidence source and provenance disagree.")
        if any(row.origin != self.origin for row in self.records):
            raise ValueError("Observation origin differs from the snapshot.")
        if len({row.id for row in self.records}) != len(self.records):
            raise ValueError("Duplicate observation identity.")
        return self


def known_execution(context: PricingContext, provider: str) -> bool:
    if context.execution == "cloud_api":
        return all(value is not None for value in context.dimensions)
    return context.execution == "operator_confirmed_local" and provider == "ollama" and not any(context.dimensions)


def size_band(tokens: int | None) -> SizeBand | None:
    if tokens is None:
        return None
    return "small" if tokens < 256 else "medium" if tokens < 2048 else "large"


@dataclass(frozen=True)
class Cohort:
    state: HistoryState
    origin: Origin | None = None
    records: tuple[Record, ...] = ()

    def __post_init__(self) -> None:
        if self.records:
            first = self.records[0]
            if self.state != "loaded" or any(
                (row.origin, row.identity, row.mode, row.context) != (self.origin, first.identity, first.mode, first.context)
                for row in self.records
            ):
                raise ValueError("Incompatible evidence in a single cohort.")

    def require_scope(self, identity: ModelIdentity, mode: Mode, context: PricingContext | None = None) -> None:
        if self.records:
            first = self.records[0]
            projected = context.model_copy(update={"prompt_tokens": None}) if context is not None else first.context
            if (identity, mode, projected) != (first.identity, first.mode, first.context):
                raise ValueError("Prediction scope differs from the evidence cohort.")


class EvidenceBook:
    """Index bounded immutable records once. Request-time queries do not touch storage."""

    def __init__(self, snapshot: EvidenceSnapshot | None = None, *, source_unavailable: bool = False):
        self._snapshot = snapshot
        self._unavailable = source_unavailable
        index: dict[tuple[ModelIdentity, Mode, PricingContext], list[Record]] = {}
        for row in snapshot.records if snapshot else ():
            index.setdefault((row.identity, row.mode, row.context), []).append(row)
        self._index = {key: Cohort("loaded", snapshot.origin, tuple(rows)) for key, rows in index.items()} if snapshot else {}

    def for_model(self, identity: ModelIdentity, mode: Mode, context: PricingContext) -> Cohort:
        if self._snapshot is None:
            return Cohort("source_unavailable" if self._unavailable else "not_configured")
        if not known_execution(context, identity.provider):
            return Cohort("execution_context_unverified", self._snapshot.origin)
        key = (identity, mode, context.model_copy(update={"prompt_tokens": None}))
        return self._index.get(key, Cohort("loaded", self._snapshot.origin))


def load_real_evidence(path: Path) -> EvidenceBook:
    """Load a bounded operator attestation. Benchmark files cannot be imported here."""
    with path.open("rb") as handle:
        raw = handle.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError("Evidence snapshot exceeds its size bound.")
    snapshot = EvidenceSnapshot.model_validate_json(raw)
    if snapshot.origin != "real":
        raise ValueError("Synthetic evidence is never accepted by the real-history loader.")
    return EvidenceBook(snapshot)


class OutcomeCount(Frozen):
    outcome: Outcome
    count: int


class EvidenceCoverage(Frozen):
    state: HistoryState
    origin: Origin | None
    matched: int = 0
    fresh: int = 0
    stale: int = 0
    not_yet_observed: int = 0
    used: int = 0
    missing_values: int = 0
    filtered: int = 0
    outcomes: tuple[OutcomeCount, ...] = ()
    oldest_used: datetime | None = None
    newest_used: datetime | None = None
    segment: Literal["task_and_size", "model", "none"] = "none"
    task: Category | None = None
    input_size: SizeBand | None = None


T = TypeVar("T", bound=Observation)


def recent(cohort: Cohort, records: Iterable[T], at: datetime) -> tuple[tuple[T, ...], EvidenceCoverage]:
    if at.utcoffset() is None:
        raise ValueError("Predictions require an aware timestamp.")
    rows = tuple(records)
    fresh = tuple(row for row in rows if at - FRESHNESS <= row.observed_at < at)
    counts = Counter(row.outcome for row in rows)
    return fresh, EvidenceCoverage(
        state=cohort.state, origin=cohort.origin, matched=len(rows), fresh=len(fresh),
        stale=sum(row.observed_at < at - FRESHNESS for row in rows),
        not_yet_observed=sum(row.observed_at >= at for row in rows),
        outcomes=tuple(OutcomeCount(outcome=outcome, count=count) for outcome, count in sorted(counts.items())),
    )


def select_segment(
    rows: tuple[T, ...], coverage: EvidenceCoverage, task: Category | None, size: SizeBand | None,
) -> tuple[tuple[T, ...], EvidenceCoverage]:
    exact = tuple(row for row in rows if (row.task, row.input_size) == (task, size)) if task or size else ()
    model = tuple(row for row in rows if row.task is None and row.input_size is None)
    use_exact = len(exact) >= MIN_SAMPLES or not model and bool(exact)
    used = exact if use_exact else model
    segment = ("task_and_size" if use_exact else "model") if used else "none"
    return used, coverage.model_copy(update={
        "used": len(used), "segment": segment, "task": task if use_exact else None, "input_size": size if use_exact else None,
        "oldest_used": min((row.observed_at for row in used), default=None),
        "newest_used": max((row.observed_at for row in used), default=None),
    })


def coverage_limits(coverage: EvidenceCoverage) -> tuple[str, ...]:
    if coverage.state != "loaded":
        return (coverage.state,)
    if coverage.used >= MIN_SAMPLES:
        return ()
    if coverage.fresh == 0 and coverage.stale > 0:
        return ("no_fresh_evidence",)
    return ("insufficient_compatible_samples",)
