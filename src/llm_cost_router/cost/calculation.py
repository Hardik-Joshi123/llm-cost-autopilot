"""Calculate supported token charges for one foreground provider execution."""

from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from typing import Literal

from llm_cost_router.cost.accounting import BillableUsage, prepare_accounting
from llm_cost_router.cost.money import ZERO, CostComponent, known_subtotal, price_components
from llm_cost_router.cost.pricing import PricingContext, PricingRegistry, PricingResolution
from llm_cost_router.providers.interface import TokenUsage

ActualCostStatus = Literal[
    "calculated", "partial", "missing_usage", "incomplete_usage", "inconsistent_usage", "unresolved_pricing",
    "unsupported_conditions", "model_unresolved", "local_no_api_charge",
]


@dataclass(frozen=True)
class ActualCost:
    provider: str
    requested_model: str
    returned_model: str | None
    started_at: datetime
    context: PricingContext
    price: PricingResolution
    currency: Literal["USD"] | None
    usage: BillableUsage
    components: tuple[CostComponent, ...]
    subtotal: Decimal | None
    total: Decimal | None
    status: ActualCostStatus
    reasons: tuple[str, ...]
    separate_charges: tuple[str, ...]
    scope: Literal["foreground_api_token_charges"] = "foreground_api_token_charges"


def calculate_actual_cost(
    provider: str,
    requested_model: str,
    returned_model: str | None,
    usage: TokenUsage | None,
    *,
    registry: PricingRegistry,
    context: PricingContext,
    started_at: datetime,
    returned_revision: str | None = None,
    reported_provider: str | None = None,
) -> ActualCost:
    """Use the dispatch timestamp and the exact observed native model for rates."""
    if returned_model is not None and not returned_model.strip():
        returned_model = None
    basis = prepare_accounting(
        provider, returned_model or requested_model, usage,
        registry=registry, context=context, at=started_at, revision=returned_revision,
    )
    price = basis.price
    classified = basis.usage
    reasons = list(classified.limitations + classified.inconsistencies)
    separate = []
    if classified.cache_storage_usage_unobserved:
        separate.append("cache_storage_unobserved")
    if "anthropic_server_tool_charges_separate" in classified.limitations:
        separate.append("server_tool_charges")
    if "gemini_tool_prompt_allocation_unresolved" in classified.limitations:
        separate.append("tool_prompt_charges_unresolved")

    status: ActualCostStatus
    components: tuple[CostComponent, ...] = ()
    total = subtotal = None
    currency = None
    if reported_provider is not None and reported_provider != provider:
        status, price = "model_unresolved", PricingResolution("unknown_model_price")
        reasons.append("returned_provider_mismatch")
    elif price.status == "local_no_api_charge":
        separate.append("infrastructure_cost_unobserved")
        if classified.inconsistencies:
            status = "inconsistent_usage"
        elif usage is None:
            status = "missing_usage"
        elif classified.input.native.count is None and classified.output.native.count is None:
            status = "incomplete_usage"
        else:
            status, currency, total = "local_no_api_charge", "USD", ZERO
    else:
        if returned_model is None:
            price = PricingResolution("unknown_model_price")
            reasons.append("returned_model_unobserved")
        if classified.inconsistencies:
            status = "inconsistent_usage"
        elif usage is None:
            status = "missing_usage"
        elif returned_model is None:
            status = "model_unresolved"
        elif price.status == "conditions_unresolved":
            status = "unsupported_conditions"
        elif price.record is None:
            status = "unresolved_pricing"
        else:
            currency = price.record.currency
            components = price_components(price.record, (
                (category, quantity.count) for category, quantity in classified.disjoint_quantities
                if category in ("standard_input", "standard_output", "cached_input") or quantity.count is not None
            ))
            if classified.output.partial_standard.count is not None:
                components = tuple(
                    replace(item, quantity_is_partial=True) if item.category == "standard_output" else item
                    for item in components
                )
            subtotal = known_subtotal(components)
            reasons.extend(f"missing_rate:{category}" for category in basis.missing_rates)
            if basis.ready_for_token_pricing:
                status, total = "calculated", subtotal
            else:
                status = "partial" if subtotal is not None else "incomplete_usage"
        if price.record is None and price.status not in reasons:
            reasons.append(price.status)

    return ActualCost(
        provider, requested_model, returned_model, started_at, basis.context, price, currency,
        classified, components, subtotal, total, status, tuple(reasons), tuple(separate),
    )
