"""Workload, run metadata and coverage-aware benchmark statistics."""

from collections import Counter
from decimal import Decimal, localcontext
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import mean, median
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.cost.aggregation import RequestCostSummary
from llm_cost_router.cost.money import sum_known_amounts
from llm_cost_router.models.capabilities import ProviderCapability

Policy = Literal["fixed", "routing"]
Label = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")]
LimCount = Annotated[int, Field(strict=True, ge=1, le=4)]
Scenario = Literal["success", "unknown", "partial", "timeout", "provider_error", "incomplete_stream", "zero"]


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: Label
    task: str = Field(min_length=1, max_length=80)
    request: CompletionRequest
    required: tuple[ProviderCapability, ...] = ()
    scenario: Scenario = "success"
    answer: str = Field(default="synthetic answer", max_length=256)
    expected: str | None = Field(default=None, max_length=256)

    @model_validator(mode="after")
    def streaming_fixture(self) -> Self:
        if self.scenario == "incomplete_stream" and not self.request.stream:
            raise ValueError("An incomplete stream fixture requires a streaming request.")
        return self


class Workload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    version: Label
    cases: Annotated[tuple[Case, ...], Field(min_length=1, max_length=32)]

    @model_validator(mode="after")
    def unique_cases(self) -> Self:
        if len({case.id for case in self.cases}) != len(self.cases):
            raise ValueError("Workload case IDs must be unique.")
        return self


def load_workload(path: Path) -> tuple[Workload, str]:
    with path.open("rb") as handle:
        contents = handle.read(65537)
    if len(contents) > 65536:
        raise ValueError("Workload file exceeds 64 KiB.")
    return Workload.model_validate_json(contents), sha256(contents).hexdigest()


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    mode: Literal["offline"] = "offline"
    fixed_model: Label = "gpt-4o"
    concurrency: LimCount = 1
    repetitions: LimCount = 1
    timeout_seconds: Annotated[float, Field(gt=0, le=20, allow_inf_nan=False)] = 5
    verification: Literal["existing_gateway_policy"] = "existing_gateway_policy"
    warmup: Literal["none"] = "none"
    accounting: Literal["strict_isolated"] = "strict_isolated"
    pricing: Literal["synthetic-v1"] = "synthetic-v1"


class Sample(BaseModel):
    case_id: str
    repetition: int
    policy: Policy
    model: str
    native_model: str
    ledger_id: UUID | None = None
    http_status: int | None = None
    eligible: bool
    outcome: str
    streaming: bool = False
    correct: bool | None = None
    foreground_ms: float | None = None
    elapsed_ms: float | None = None
    adapter_ms: float | None = None
    first_delta_ms: float | None = None
    background_wait_ms: float | None = None
    charge: RequestCostSummary | None = None


class Comparison(BaseModel):
    population: Literal["all_requested", "matched_complete"]
    matched: int
    requested: int
    currency: str | None = None
    baseline: Decimal | None = None
    comparison: Decimal | None = None
    savings_amount: Decimal | None = None
    savings_percent: Decimal | None = None
    status: Literal["resolved", "zero_baseline", "incomplete", "incompatible"]


def _ratio(numerator: Decimal, denominator: Decimal) -> Decimal:
    # Ratios are presentation metrics. The monetary totals and difference stay exact.
    with localcontext() as context:
        context.prec = 34
        return numerator / denominator


def comparisons(baseline: list[Sample], routed: list[Sample]) -> tuple[Comparison, Comparison]:
    pairs_a = {(sample.case_id, sample.repetition): sample for sample in baseline}
    pairs_b = {(sample.case_id, sample.repetition): sample for sample in routed}
    if len(pairs_a) != len(baseline) or len(pairs_b) != len(routed):
        raise ValueError("Duplicate comparison sample.")
    universe = pairs_a.keys() | pairs_b.keys()
    matched = []
    incompatible = False
    for key in sorted(pairs_a.keys() & pairs_b.keys()):
        left, right = pairs_a[key], pairs_b[key]
        a, b = left.charge, right.charge
        if (
            not left.eligible or not right.eligible or a is None or b is None
            or a.status != "complete" or b.status != "complete" or a.total is None or b.total is None
        ):
            continue
        if a.currency is None or a.currency != b.currency or a.scope != b.scope:
            incompatible = True
            continue
        matched.append((a, b))
    conditions = {(a.currency, a.scope) for a, _ in matched}
    each = dict(matched=len(matched), requested=len(universe))
    if len(conditions) > 1 or not matched:
        status = "incompatible" if incompatible or len(conditions) > 1 else "incomplete"
        def unavailable(population):
            return Comparison.model_validate(dict(each, population=population, status=status))
        return unavailable("all_requested"), unavailable("matched_complete")

    start, end = sum_known_amounts(a.total for a, _ in matched), sum_known_amounts(b.total for _, b in matched)
    assert start is not None and end is not None
    difference = sum_known_amounts((start, end.copy_negate()))
    assert difference is not None
    with localcontext() as context:
        context.prec = 34
        percent = _ratio(difference, start) * 100 if start > 0 else None
    totals = dict(each, baseline=start, comparison=end, currency=next(iter(conditions))[0],
                  savings_amount=difference, savings_percent=percent, status="resolved" if start > 0 else "zero_baseline")
    matched_summary = Comparison.model_validate(dict(totals, population="matched_complete"))
    full = (Comparison.model_validate(dict(totals, population="all_requested")) if len(matched) == len(universe)
            else Comparison.model_validate(dict(each, population="all_requested",
                                                status="incompatible" if incompatible else "incomplete")))
    return full, matched_summary


def _latencies(values: list[float | None]) -> dict[str, float | int | None]:
    known = sorted(value for value in values if value is not None)
    return {
        "count": len(known), "mean": mean(known) if known else None, "p50": median(known) if known else None,
        "p95": known[ceil(len(known) * 0.95) - 1] if known else None,
        "min": known[0] if known else None, "max": known[-1] if known else None,
    }


def metrics(samples: list[Sample]) -> dict:
    charges = [sample.charge for sample in samples if sample.charge is not None]
    complete = [charge for charge in charges if charge.status == "complete" and charge.total is not None]
    attempted = [sample for sample in samples if sample.charge and sample.charge.counts
                 and sample.charge.counts.potentially_dispatched]
    streams_attempted = sum(sample.streaming for sample in attempted)
    completed = [sample for sample in samples if sample.outcome == "completed"]
    eligible = sum(sample.eligible for sample in samples)
    currencies = {charge.currency for charge in charges if charge.known_subtotal is not None}
    compatible = len(currencies) == 1 and len({charge.scope for charge in charges}) == 1
    complete_total = sum_known_amounts(charge.total for charge in complete) if compatible else None
    fully_accounted_completed = [
        sample.charge.total for sample in completed if sample.charge is not None and sample.charge.status == "complete"
        and sample.charge.total is not None
    ]
    complete_success_total = sum_known_amounts(fully_accounted_completed) if compatible else None
    outcome = Counter(sample.outcome for sample in samples)
    return {
        "requested": len(samples), "eligible": eligible, "attempted": len(attempted), "completed": len(completed),
        "failed": eligible - len(completed), "unsupported": len(samples) - eligible,
        "complete_accounting": len(complete), "eligible_partial_or_unknown": eligible - len(complete),
        "known_priced_attempts": sum(charge.counts.potentially_dispatched - charge.counts.unpriced
                                     for charge in charges if charge.counts),
        "unknown_cost_attempts": sum(charge.counts.unpriced for charge in charges if charge.counts),
        "currency": next(iter(currencies)) if compatible else None,
        "known_subtotal": sum_known_amounts(charge.known_subtotal for charge in charges) if compatible else None,
        "total": complete_total if len(complete) == len(samples) else None,
        "generation_subtotal": sum_known_amounts(charge.generation_subtotal for charge in charges) if compatible else None,
        "verification_subtotal": sum_known_amounts(charge.verification_subtotal for charge in charges) if compatible else None,
        "retry_fallback_subtotal": sum_known_amounts(
            charge.by_purpose.get(purpose) for charge in charges for purpose in ("retry", "fallback")
        ) if compatible else None,
        "mean_per_completely_accounted": _ratio(complete_total, Decimal(len(complete))) if complete_total is not None else None,
        "mean_per_completely_accounted_completion": (
            _ratio(complete_success_total, Decimal(len(fully_accounted_completed))) if complete_success_total is not None else None
        ),
        "accounted_completed_denominator": len(fully_accounted_completed),
        "outcomes": dict(sorted(outcome.items())),
        "provider_error_rate": _ratio(Decimal(sum(sample.outcome == "provider_error" for sample in attempted)),
                                      Decimal(len(attempted))) if attempted else None,
        "timeout_rate": _ratio(Decimal(sum(sample.outcome == "timeout" for sample in attempted)),
                               Decimal(len(attempted))) if attempted else None,
        "streams_attempted": streams_attempted,
        "incomplete_stream_rate": _ratio(Decimal(sum(sample.streaming and sample.outcome == "incomplete_stream"
                                                     for sample in attempted)),
                                         Decimal(streams_attempted)) if streams_attempted else None,
        "objective_checked": sum(sample.correct is not None for sample in samples),
        "objective_passed": sum(sample.correct is True for sample in samples),
        "latency_ms": {name: _latencies([getattr(sample, name) for sample in samples])
                       for name in ("foreground_ms", "elapsed_ms", "adapter_ms", "first_delta_ms", "background_wait_ms")},
    }
