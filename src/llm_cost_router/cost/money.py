"""Exact USD token-rate arithmetic shared by estimates and observed charges."""

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal, Inexact, localcontext

from llm_cost_router.cost.accounting import RateCategory
from llm_cost_router.cost.pricing import PricingRecord

ZERO = Decimal(0)


@dataclass(frozen=True)
class CostComponent:
    category: RateCategory
    tokens: int | None
    rate_per_million: Decimal | None
    amount: Decimal | None
    quantity_is_partial: bool = False


def _exact_context(precision: int) -> Context:
    context = Context(prec=precision, Emax=MAX_EMAX, Emin=MIN_EMIN)
    context.traps[Inexact] = True
    return context


def token_charge(tokens: int, rate_per_million: Decimal) -> Decimal:
    """Multiply and shift the decimal point six places, without quantization."""
    if type(tokens) is not int or tokens < 0:
        raise ValueError("Token counts must be nonnegative integers.")
    if not isinstance(rate_per_million, Decimal) or not rate_per_million.is_finite() or rate_per_million < 0:
        raise ValueError("Token rates must be finite, nonnegative decimals.")
    if tokens == 0 or rate_per_million.is_zero():
        return ZERO
    count = Decimal(tokens)
    precision = len(count.as_tuple().digits) + len(rate_per_million.as_tuple().digits)
    with localcontext(_exact_context(precision)):
        return (count * rate_per_million).scaleb(-6)


def price_components(
    record: PricingRecord | None, quantities: Iterable[tuple[RateCategory, int | None]],
) -> tuple[CostComponent, ...]:
    """Project evidence with a single currency and pricing version."""
    result = []
    for category, quantity in quantities:
        rate = getattr(record.rates, category) if record is not None else None
        amount = None
        if quantity is not None and record is not None:
            if quantity == 0:
                amount = ZERO
            elif rate is not None:
                amount = token_charge(quantity, rate)
        result.append(CostComponent(category, quantity, rate, amount))
    return tuple(result)


def known_subtotal(components: Iterable[CostComponent]) -> Decimal | None:
    return sum_known_amounts(item.amount for item in components)


def sum_known_amounts(values: Iterable[Decimal | None]) -> Decimal | None:
    """Sum exact observed amounts without rounding or replacing absence with zero."""
    amounts = [amount for amount in values if amount is not None]
    if not amounts:
        return None
    nonzero = [amount for amount in amounts if amount]
    if not nonzero:
        return ZERO
    low = min(int(amount.as_tuple().exponent) for amount in nonzero)
    high = max(amount.adjusted() for amount in nonzero)
    with localcontext(_exact_context(high - low + 1 + len(str(len(nonzero))))):
        return sum(nonzero, ZERO)
