"""Model-specific output predictions and B05 foreground scenarios."""

from datetime import datetime
from decimal import Decimal
from statistics import median_low
from typing import Literal

from llm_cost_router.classifier.categorization import Category
from llm_cost_router.cost.estimation import EstimateAssumptions, OutputBasis, estimate_cost
from llm_cost_router.cost.money import CostComponent
from llm_cost_router.cost.pricing import PricingContext, PricingRegistry, PricingStatus
from llm_cost_router.models.types import ModelConfig
from llm_cost_router.providers.interface import ProviderRequest
from llm_cost_router.router.eligibility import ModelIdentity
from llm_cost_router.router.prediction_evidence import (
    Cohort, EvidenceCoverage, Frozen, MIN_SAMPLES, Mode, OutputObservation, coverage_limits, recent, select_segment, size_band,
)


class CostPrediction(Frozen):
    version: Literal["candidate-cost-v1"] = "candidate-cost-v1"
    identity: ModelIdentity
    scope: Literal["foreground_generation_supported_token_charges"] = "foreground_generation_supported_token_charges"
    status: Literal["scenario", "historical", "synthetic", "unknown"]
    input_tokens: int | None
    predicted_output_tokens: int | None = None
    scenario_output_tokens: int | None = None
    output_method: Literal["recent_standard_output_median", "b05_request_cap", "b05_model_cap", "unknown"]
    output_basis: OutputBasis
    pricing_status: PricingStatus | None = None
    price_record_id: str | None = None
    price_conditions: PricingContext
    currency: Literal["USD"] | None = None
    foreground_estimate: Decimal | None = None
    known_subtotal: Decimal | None = None
    request_total_estimate: None = None
    cache_scenario: Literal["no_cache", "hypothetical_read"] = "no_cache"
    assumed_cached_input_tokens: int = 0
    components: tuple[CostComponent, ...] = ()
    evidence: EvidenceCoverage
    limitations: tuple[str, ...]


def predict_cost(
    model: ModelConfig, request: ProviderRequest, input_estimate: int | None, cohort: Cohort, *,
    registry: PricingRegistry, context: PricingContext, at: datetime, task: Category | None = None,
    hypothetical_cached_input_tokens: int | None = None, mode: Mode = "unary",
) -> CostPrediction:
    identity = ModelIdentity.from_model(model)
    cohort.require_scope(identity, mode, context)
    records, coverage = recent(cohort, (row for row in cohort.records if isinstance(row, OutputObservation)), at)
    usable = tuple(row for row in records if row.outcome == "completed" and row.standard_output_tokens is not None
                   and not row.censored and (row.output_control_tokens is None or row.standard_output_tokens < row.output_control_tokens))
    coverage = coverage.model_copy(update={"missing_values": sum(row.standard_output_tokens is None for row in records),
                                           "filtered": len(records) - len(usable)})
    sample, coverage = select_segment(usable, coverage, task, size_band(input_estimate))
    limitations = list(coverage_limits(coverage))
    limitations.append("request_total_unestimated")
    limit = request.max_tokens if request.max_tokens is not None else model.max_output_tokens
    output = median_low([row.standard_output_tokens for row in sample if row.standard_output_tokens is not None]) if (
        len(sample) >= MIN_SAMPLES
    ) else None
    if output is not None and limit is not None and output > limit:
        limitations.append("current_cap_below_historical_median")
        output = None
    method: Literal["recent_standard_output_median", "b05_request_cap", "b05_model_cap", "unknown"]
    method = ("recent_standard_output_median" if output is not None else "b05_request_cap" if request.max_tokens is not None
              else "b05_model_cap" if model.max_output_tokens is not None else "unknown")
    # A missing bounded estimate is explicit, including requests whose author
    # name budget caused B08 to withhold input sizing. Do not repeat that work.
    if input_estimate is None:
        return CostPrediction(identity=identity, status="unknown", input_tokens=None, predicted_output_tokens=output,
                              scenario_output_tokens=limit if output is None else None, output_method=method,
                              output_basis="expected" if output is not None else "request_limit" if request.max_tokens is not None
                              else "model_limit" if limit is not None else "unknown",
                              price_conditions=context, evidence=coverage,
                              limitations=(*limitations, "input_estimate_unavailable"))
    result = estimate_cost(
        model, request, registry=registry, context=context, at=at, revision=model.model_revision,
        assumptions=EstimateAssumptions(expected_output_tokens=output, estimated_input_tokens=input_estimate,
                                        hypothetical_cached_input_tokens=hypothetical_cached_input_tokens),
    )
    if output is not None and model.model_revision is None:
        limitations.append("unversioned_native_identity")
    status: Literal["scenario", "historical", "synthetic", "unknown"]
    status = ("synthetic" if cohort.origin == "synthetic" else "historical") if output is not None else (
        "scenario" if result.output_tokens is not None or result.total is not None else "unknown"
    )
    return CostPrediction(
        identity=identity, status=status, input_tokens=input_estimate, predicted_output_tokens=output,
        scenario_output_tokens=result.output_tokens if output is None else None, output_method=method,
        output_basis=result.output_basis, pricing_status=result.price.status,
        price_record_id=result.price.record.id if result.price.record else None, price_conditions=result.context,
        currency=result.currency, foreground_estimate=result.total, known_subtotal=result.subtotal,
        cache_scenario=result.cache_scenario, assumed_cached_input_tokens=result.cached_input_tokens, components=result.components,
        evidence=coverage, limitations=tuple(dict.fromkeys((*limitations, *result.reasons))),
    )
