"""Validated, private projections of pricing, usage and charge evidence."""

from datetime import datetime
from decimal import Decimal
import re
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from llm_cost_router import settings
from llm_cost_router.cost.accounting import QuantitySource, RateCategory
from llm_cost_router.cost.calculation import ActualCost, ActualCostStatus
from llm_cost_router.cost.estimation import CostEstimate, EstimateStatus
from llm_cost_router.cost.money import CostComponent
from llm_cost_router.cost.pricing import Count, PricingConditions, PricingContext, PricingRates, PricingRecord, PricingStatus
from llm_cost_router.observability.logging import redact_sensitive_text
from llm_cost_router.providers.interface import Outcome, TokenUsage

Purpose = Literal["original", "retry", "fallback", "reference", "judge", "verification", "escalation"]
TerminalStatus = Literal["completed", "provider_failure", "timeout", "cancelled", "incomplete", "not_dispatched"]
VerificationState = Literal["not_required", "scheduled", "running", "completed", "failed"]
Currency = Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]{0,159}\Z")


def _redact(value: str) -> str:
    secrets = {secret for secret in (
        settings.OPENAI_API_KEY, settings.ANTHROPIC_API_KEY, settings.GEMINI_API_KEY,
        settings.POSTGRES_PASSWORD, settings.REDIS_PASSWORD,
    ) if secret}
    return redact_sensitive_text(value, secrets)


def safe_identifier(value: str | None) -> str | None:
    if value and _ID.fullmatch(value) and "://" not in value and _redact(value) == value:
        return value
    return None


def _money(value: object) -> object:
    if type(value) not in (Decimal, str):
        raise ValueError("Use an exact monetary value.")
    return value


Amount = Annotated[Decimal, BeforeValidator(_money), Field(ge=0, allow_inf_nan=False)]


class EvidenceModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PricingSnapshot(EvidenceModel):
    id: str
    provider: str
    native_model: str
    revision: str | None
    currency: Currency
    unit: Literal["per_million_tokens"]
    provenance: str
    verification: str
    observation_id: str | None
    observed_on: str | None
    application_approved_at: datetime | None
    effective_from: datetime | None
    effective_until: datetime | None
    conditions: PricingConditions
    rates: PricingRates

    @classmethod
    def capture(cls, record: PricingRecord) -> Self:
        # Operator provenance may be a URL. Keep the source location without
        # credentials, query arguments, fragments, or arbitrary response metadata.
        candidate = _redact(record.provenance)[:512]
        if "://" in candidate:
            try:
                url = urlsplit(candidate)
                candidate = (
                    urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))
                    if url.scheme in {"http", "https"} and url.hostname else "[unavailable]"
                )
            except ValueError:
                candidate = "[unavailable]"
        return cls(
            id=safe_identifier(record.id) or "[unavailable]", provider=record.provider,
            native_model=safe_identifier(record.native_model) or "[unavailable]", revision=safe_identifier(record.revision),
            currency=record.currency, unit=record.unit, provenance=candidate, verification=record.verification,
            observation_id=safe_identifier(record.observation_id),
            observed_on=record.observed_on.isoformat() if record.observed_on else None,
            application_approved_at=record.application_approved_at, effective_from=record.effective_from,
            effective_until=record.effective_until, conditions=record.conditions, rates=record.rates,
        )


class ComponentSnapshot(EvidenceModel):
    category: RateCategory
    tokens: Count | None
    rate_per_million: Amount | None
    amount: Amount | None
    quantity_is_partial: bool

    @classmethod
    def capture(cls, component: CostComponent) -> Self:
        return cls(category=component.category, tokens=component.tokens, rate_per_million=component.rate_per_million,
                   amount=component.amount, quantity_is_partial=component.quantity_is_partial)


class EstimateSnapshot(EvidenceModel):
    at: datetime
    input_tokens: Count
    output_tokens: Count | None
    cached_input_tokens: Count
    methods: tuple[str, ...]
    status: EstimateStatus
    currency: Currency | None
    pricing_status: PricingStatus
    price: PricingSnapshot | None
    context: PricingContext
    components: tuple[ComponentSnapshot, ...]
    subtotal: Amount | None
    total: Amount | None
    reasons: tuple[str, ...]

    @classmethod
    def capture(cls, estimate: CostEstimate) -> Self:
        return cls(
            at=estimate.at, input_tokens=estimate.input_tokens, output_tokens=estimate.output_tokens,
            cached_input_tokens=estimate.cached_input_tokens,
            methods=(estimate.input_method, estimate.output_basis, estimate.cache_scenario),
            status=estimate.status, currency=estimate.currency, pricing_status=estimate.price.status,
            price=PricingSnapshot.capture(estimate.price.record) if estimate.price.record else None,
            context=estimate.context, components=tuple(ComponentSnapshot.capture(c) for c in estimate.components),
            subtotal=estimate.subtotal, total=estimate.total, reasons=estimate.reasons,
        )


class NativeUsage(EvidenceModel):
    input_tokens: Count | None
    output_tokens: Count | None
    inclusive_tokens: Count | None
    total_tokens: Count | None
    total_source: QuantitySource | None


class QuantitySnapshot(EvidenceModel):
    category: str
    count: Count | None
    source: QuantitySource


class AttemptEvidence(EvidenceModel):
    status: TerminalStatus
    received_response: bool = False
    reported_model: str | None = None
    provider_response_id: str | None = None
    outcome: Outcome | None = None
    finish_reason: str | None = None
    latency_ms: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    error_code: str | None = None
    timeout_boundary: Literal["foreground", "attempt", "stream_first", "stream_idle", "stream_total", "verification", "recovery", "sdk"] | None = None
    execution_cap_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    native_usage: NativeUsage | None = None
    quantities: tuple[QuantitySnapshot, ...] = ()
    pricing_status: PricingStatus | None = None
    pricing_at: datetime | None = None
    context: PricingContext | None = None
    price: PricingSnapshot | None = None
    components: tuple[ComponentSnapshot, ...] = ()
    usage_issues: tuple[str, ...] = ()
    charge_status: ActualCostStatus | None = None
    subtotal: Amount | None = None
    total: Amount | None = None
    currency: Currency | None = None
    separate_charges: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_financial_state(self) -> Self:
        if (self.subtotal is not None or self.total is not None) and self.currency is None:
            raise ValueError("Monetary evidence requires a currency.")
        if self.total is not None and self.charge_status not in {"calculated", "local_no_api_charge"}:
            raise ValueError("Only supported complete charges have totals.")
        if self.subtotal is not None and self.total is not None and self.subtotal != self.total:
            raise ValueError("Known subtotal and complete total must agree when both are present.")
        if self.status == "not_dispatched" and (
            self.received_response or self.native_usage is not None or self.subtotal is not None or self.total is not None
        ):
            raise ValueError("An excluded operation cannot contain dispatch evidence.")
        for value in (self.reported_model, self.provider_response_id, self.finish_reason, self.error_code):
            if value is not None and safe_identifier(value) is None:
                raise ValueError("Unsafe provider evidence identifier.")
        return self

    @classmethod
    def capture(
        cls, status: TerminalStatus, actual: ActualCost, usage: TokenUsage | None,
        *, received_response: bool = False, outcome: Outcome | None = None, finish_reason: str | None = None,
        latency_ms: float | None = None, error_code: str | None = None, provider_response_id: str | None = None,
    ) -> Self:
        usage_summary = None
        if usage is not None:
            usage_summary = NativeUsage(
                input_tokens=actual.usage.input.native.count, output_tokens=actual.usage.output.native.count,
                inclusive_tokens=actual.usage.input.inclusive.count, total_tokens=actual.usage.total_tokens,
                total_source=actual.usage.total_source,
            )
        quantities = (*actual.usage.disjoint_quantities,
                      ("cache_creation_observed", actual.usage.input.cache_creation),
                      ("reasoning_observed", actual.usage.output.reasoning),
                      ("tool_prompt_observed", actual.usage.input.tool_prompt),
                      ("local_cached_prompt", actual.usage.input.local_cached_prompt),
                      ("local_uncached_prompt", actual.usage.input.local_uncached_prompt))
        return cls(
            status=status, received_response=received_response, reported_model=safe_identifier(actual.returned_model),
            provider_response_id=safe_identifier(provider_response_id),
            outcome=outcome, finish_reason=safe_identifier(finish_reason), latency_ms=latency_ms,
            error_code=safe_identifier(error_code), native_usage=usage_summary,
            quantities=tuple(QuantitySnapshot(category=k, count=q.count, source=q.source) for k,q in quantities),
            pricing_status=actual.price.status, pricing_at=actual.started_at, context=actual.context,
            price=PricingSnapshot.capture(actual.price.record) if actual.price.record else None,
            components=tuple(ComponentSnapshot.capture(c) for c in actual.components),
            usage_issues=actual.reasons, charge_status=actual.status, subtotal=actual.subtotal, total=actual.total,
            currency=actual.currency, separate_charges=actual.separate_charges,
        )
