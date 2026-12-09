"""Admission estimates derived from the dispatched text request and dated prices."""

from typing import Literal, Self

from pydantic import Field, model_validator

from llm_cost_router.core.exceptions import LedgerUnavailableError
from llm_cost_router.cost.estimation import CostEstimate
from llm_cost_router.cost.ledger_evidence import Amount, EvidenceModel, safe_identifier
from llm_cost_router.cost.money import ZERO, sum_known_amounts, token_charge
from llm_cost_router.cost.pricing import Count
from llm_cost_router.providers.interface import ProviderRequest


class BudgetAdmissionError(LedgerUnavailableError):
    error_code = "BUDGET_AUTHORIZATION_UNAVAILABLE"
    default_client_detail = "Financial authorization for this operation is unavailable."

    def __init__(self, reason: str, *, error_code: str | None = None, http_status: int | None = None) -> None:
        super().__init__("Financial authorization for this operation is unavailable.",
                         error_code=error_code, http_status=http_status)
        self.reason = reason


class ReservationProposal(EvidenceModel):
    currency: Literal["USD"] = "USD"
    method: Literal["buffered_text_v1", "local_api_zero"]
    expected: Amount
    amount: Amount
    input_tokens: Count
    output_cap: Count | None
    price_id: str | None
    provider: str = Field(max_length=32)
    model: str = Field(max_length=160)

    @model_validator(mode="after")
    def validate_proposal(self) -> Self:
        if self.amount < self.expected or any(not safe_identifier(s) for s in (self.provider, self.model)):
            raise ValueError("Invalid reservation evidence.")
        if self.method == "local_api_zero":
            if self.provider != "ollama" or self.amount or self.price_id is not None:
                raise ValueError("Local zero requires confirmed local API terms.")
        elif self.output_cap is None or self.output_cap <= 0 or not safe_identifier(self.price_id):
            raise ValueError("Buffered estimates require a known output control and dated pricing.")
        if any(value and (value.adjusted() > 24 or int(value.as_tuple().exponent) < -120)
               for value in (self.expected, self.amount)):
            raise ValueError("Reservation amount is outside the supported precision envelope.")
        return self


def proposal_for(estimate: CostEstimate | None, request: ProviderRequest | None) -> ReservationProposal:
    if (estimate is None or request is None or estimate.requested_model != request.model
            or estimate.total is None or estimate.currency != "USD"):
        raise BudgetAdmissionError("estimate_unavailable")
    common = dict(provider=estimate.provider, model=request.model, expected=estimate.total,
                  input_tokens=estimate.input_tokens, output_cap=request.max_tokens)
    if estimate.status == "local_no_api_charge":
        return ReservationProposal(method="local_api_zero", amount=ZERO, price_id=None, **common)
    record = estimate.price.record
    if (estimate.status != "estimated" or estimate.cache_scenario != "no_cache" or record is None
            or request.extra_params or request.max_tokens is None or request.max_tokens != estimate.output_tokens
            or record.conditions.min_prompt_tokens is not None or record.conditions.max_prompt_tokens_exclusive is not None
            or not safe_identifier(record.id)):
        raise BudgetAdmissionError("estimate_unavailable")
    rates = record.rates
    # Maximum of published input allocations, a 2x + 64-token prompt
    # allowance, and 2x output allowance for unbounded billed-token variation.
    # These are conservative planning assumptions, with no guaranteed ceiling.
    if rates.standard_input is None or rates.standard_output is None:
        raise BudgetAdmissionError("estimate_unavailable")
    input_rate = max(value for name in ("standard_input", "cached_input", "cache_write", "cache_write_5m", "cache_write_1h")
                     if (value := getattr(rates, name)) is not None)
    total = sum_known_amounts((
        token_charge(2 * estimate.input_tokens + 64, input_rate),
        token_charge(2 * request.max_tokens, rates.standard_output),
    ))
    assert total is not None
    try:
        return ReservationProposal(method="buffered_text_v1", amount=total, price_id=record.id, **common)
    except ValueError:
        raise BudgetAdmissionError("estimate_unavailable") from None
