"""Deterministic pre-execution scenarios for text requests."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

from llm_cost_router.cost.accounting import RateCategory
from llm_cost_router.cost.money import ZERO, CostComponent, known_subtotal, price_components
from llm_cost_router.cost.pricing import Count, PricingContext, PricingRegistry, PricingResolution
from llm_cost_router.models.types import ModelConfig
from llm_cost_router.providers.input_estimation import framed_input_tokens
from llm_cost_router.providers.interface import ProviderRequest

OutputBasis = Literal["expected", "request_limit", "model_limit", "unknown"]
EstimateStatus = Literal["estimated", "partial", "unresolved", "local_no_api_charge"]


class EstimateAssumptions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    expected_output_tokens: Count | None = None
    estimated_input_tokens: Count | None = None
    hypothetical_cached_input_tokens: Count | None = None


@dataclass(frozen=True)
class CostEstimate:
    provider: str
    requested_model: str
    at: datetime
    context: PricingContext
    price: PricingResolution
    currency: Literal["USD"] | None
    input_tokens: int
    output_tokens: int | None
    input_method: Literal["utf8_bytes_v1"]
    output_basis: OutputBasis
    output_control: str | None
    cache_scenario: Literal["no_cache", "hypothetical_read"]
    cached_input_tokens: int
    components: tuple[CostComponent, ...]
    subtotal: Decimal | None
    total: Decimal | None
    status: EstimateStatus
    reasons: tuple[str, ...]


_OUTPUT_CONTROLS = {
    "openai": "chat_completions_output_control",
    "anthropic": "messages_max_tokens",
    "gemini": "generate_content_max_output_tokens",
    "ollama": "chat_num_predict",
}


def _estimate_input(request: ProviderRequest) -> int:
    return framed_input_tokens(request.get_effective_messages(), request.system_instruction)


def _estimate_output(
    model: ModelConfig, request: ProviderRequest, expected: int | None,
) -> tuple[int | None, OutputBasis]:
    limit = request.max_tokens if request.max_tokens is not None else model.max_output_tokens
    if model.max_output_tokens is not None and limit is not None and limit > model.max_output_tokens:
        raise ValueError("Output limit exceeds the configured model cap.")
    if expected is not None:
        if limit is not None and expected > limit:
            raise ValueError("Expected output exceeds the effective output control.")
        return expected, "expected"
    if request.max_tokens is not None:
        return request.max_tokens, "request_limit"
    if model.max_output_tokens is not None:
        return model.max_output_tokens, "model_limit"
    return None, "unknown"


def estimate_cost(
    model: ModelConfig,
    request: ProviderRequest,
    *,
    registry: PricingRegistry,
    context: PricingContext,
    at: datetime,
    assumptions: EstimateAssumptions = EstimateAssumptions(),
    revision: str | None = None,
) -> CostEstimate:
    """Estimate one no-cache or hypothetical-cache token-charge scenario."""
    if model.provider_model_name.strip() != request.model:
        raise ValueError("Estimate requires the selected provider-native model.")
    estimated_input = assumptions.estimated_input_tokens
    if estimated_input is None:
        estimated_input = _estimate_input(request)
    estimated_output, basis = _estimate_output(model, request, assumptions.expected_output_tokens)
    cached = assumptions.hypothetical_cached_input_tokens
    if cached is not None and cached > estimated_input:
        raise ValueError("Hypothetical cache allocation exceeds the estimated input.")
    estimate_context = context.model_copy(update={"prompt_tokens": estimated_input})
    price = registry.resolve(model.provider, request.model, context=estimate_context, at=at, revision=revision)
    quantities: tuple[tuple[RateCategory, int | None], ...] = (
        ("standard_input", estimated_input - (cached or 0)), ("standard_output", estimated_output),
        ("cached_input", cached),
    )
    components = price_components(price.record, (item for item in quantities if item[0] != "cached_input" or cached is not None))
    reasons: list[str] = []
    status: EstimateStatus
    currency = price.record.currency if price.record is not None else None
    subtotal = known_subtotal(components)
    total = None
    if price.status == "local_no_api_charge":
        status, currency, total = "local_no_api_charge", "USD", ZERO
        reasons.append("infrastructure_cost_unobserved")
    else:
        if price.record is None:
            reasons.append(price.status)
        if estimated_output is None:
            reasons.append("output_assumption_missing")
        if price.record is not None:
            reasons.extend(f"missing_rate:{item.category}" for item in components if item.tokens and item.rate_per_million is None)
        if not reasons:
            status, total = "estimated", subtotal
        else:
            status = "partial" if subtotal is not None else "unresolved"
    return CostEstimate(
        model.provider, request.model, at, estimate_context, price, currency, estimated_input, estimated_output,
        "utf8_bytes_v1", basis, _OUTPUT_CONTROLS.get(model.provider), "no_cache" if cached is None else "hypothetical_read",
        cached or 0, components, subtotal, total, status, tuple(reasons),
    )
