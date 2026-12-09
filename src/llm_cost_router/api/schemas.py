"""Pydantic v2 request and response schemas for LLM Cost Autopilot API.

Provides explicit, validated, and serialized data contracts for all public API endpoints.
Maintains strict compatibility with centralized RFC 7807 error handling and sanitization.
"""

from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from llm_cost_router.cost.calculation import ActualCost, ActualCostStatus
from llm_cost_router.cost.aggregation import RequestCostSummary
from llm_cost_router.cost.estimation import CostEstimate, EstimateStatus, OutputBasis
from llm_cost_router.cost.pricing import PricingStatus
from llm_cost_router.models.capabilities import CapabilityState, ProviderCapability
from llm_cost_router.providers.interface import ChatMessage
from llm_cost_router.providers.normalization import Outcome
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.storage.stats import Stats

# Alias for API response clarity
StatsResponse = Stats


class CompletionRequest(BaseModel):
    """Request model for POST /v1/completions."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=False,
    )

    prompt: str | None = Field(
        None,
        min_length=1,
        max_length=100_000,
        description="The input prompt text to be routed and processed by an LLM.",
    )
    messages: list[ChatMessage] | None = Field(default=None, min_length=1, max_length=128)
    system_instruction: str | None = Field(default=None, min_length=1, max_length=100_000)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, gt=0, strict=True)
    stop_sequences: list[Annotated[str, Field(min_length=1)]] | None = Field(default=None, min_length=1, max_length=16)
    stream: bool = Field(default=False, strict=True)

    @field_validator("prompt", "system_instruction")
    @classmethod
    def validate_prompt_not_blank(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("Text must not be blank.")
        return v

    @model_validator(mode="after")
    def validate_input(self) -> Self:
        if (self.prompt is None) == (self.messages is None):
            raise ValueError("Provide either a prompt or messages.")
        if self.messages and sum(len(message.content) for message in self.messages) > 100_000:
            raise ValueError("Messages exceed the text limit.")
        return self


class CompletionUsage(BaseModel):
    """Public counts with an explicit source for the total."""

    input_tokens: int | None = Field(ge=0)
    output_tokens: int | None = Field(ge=0)
    input_tokens_total: int | None = Field(ge=0)
    total_tokens: int | None = Field(ge=0)
    total_source: Literal["reported", "derived", "unknown"] | None


class _MoneySummary(BaseModel):
    currency: Literal["USD"] | None
    total: Decimal | None
    known_subtotal: Decimal | None
    pricing_record_id: str | None
    pricing_status: PricingStatus
    reasons: tuple[str, ...]


class CompletionCostEstimate(_MoneySummary):
    status: EstimateStatus
    estimated_input_tokens: int
    estimated_output_tokens: int | None
    input_method: Literal["utf8_bytes_v1"]
    output_basis: OutputBasis
    output_control: str | None
    cache_scenario: Literal["no_cache", "hypothetical_read"]
    assumed_cached_input_tokens: int


class ForegroundTokenCost(_MoneySummary):
    status: ActualCostStatus
    reported_model: str | None
    separate_charges: tuple[str, ...]
    scope: Literal["foreground_api_token_charges"]


class CompletionFinancials(BaseModel):
    requested_model: str
    started_at: datetime
    estimate: CompletionCostEstimate
    foreground_token_cost: ForegroundTokenCost
    request_accounting: RequestCostSummary = Field(default_factory=lambda: RequestCostSummary(status="disabled"))

    @classmethod
    def from_costs(cls, estimate: CostEstimate, actual: ActualCost) -> Self:
        """Expose only typed financial fields, keeping raw pricing records private."""
        return cls(
            requested_model=estimate.requested_model, started_at=actual.started_at,
            estimate=CompletionCostEstimate(
                currency=estimate.currency, total=estimate.total, known_subtotal=estimate.subtotal,
                pricing_record_id=estimate.price.record.id if estimate.price.record else None,
                pricing_status=estimate.price.status, reasons=estimate.reasons, status=estimate.status,
                estimated_input_tokens=estimate.input_tokens, estimated_output_tokens=estimate.output_tokens,
                input_method=estimate.input_method, output_basis=estimate.output_basis, output_control=estimate.output_control,
                cache_scenario=estimate.cache_scenario, assumed_cached_input_tokens=estimate.cached_input_tokens,
            ),
            foreground_token_cost=ForegroundTokenCost(
                currency=actual.currency, total=actual.total, known_subtotal=actual.subtotal,
                pricing_record_id=actual.price.record.id if actual.price.record else None,
                pricing_status=actual.price.status, reasons=actual.reasons, status=actual.status,
                reported_model=actual.returned_model, separate_charges=actual.separate_charges, scope=actual.scope,
            ),
        )


class CompletionResponse(BaseModel):
    """Response model for POST /v1/completions."""

    model_config = ConfigDict(extra="ignore")

    output: str = Field(..., description="Generated model response text.")
    model_used: str = Field(..., min_length=1, description="ID of the model that served the request.")
    tier: int = Field(..., ge=1, le=3, description="Quality tier routed (1, 2, or 3).")
    reason: str = Field(..., description="Routing decision explanation.")
    input_tokens: int | None = Field(..., ge=0, description="Provider-native input prompt count, when reported.")
    output_tokens: int | None = Field(..., ge=0, description="Provider-native output count, when reported.")
    cost_usd: float | None = Field(..., ge=0.0, description="Legacy flat-rate estimate when applicable.")
    latency_ms: float = Field(..., ge=0.0, description="Execution latency in milliseconds.")
    model: str | None = None
    provider: str | None = None
    finish_reason: str | None = None
    outcome: Outcome | None = None
    usage: CompletionUsage | None = None
    request_id: str | None = None
    trace_id: str | None = None
    financial: CompletionFinancials | None = None


class ModelInfo(BaseModel):
    """Model metadata entry returned in ModelsResponse."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(..., min_length=1, description="Unique identifier of the model.")
    provider: str = Field(..., min_length=1, description="Provider name (e.g. openai, anthropic, gemini).")
    cost_per_input_token: float = Field(..., ge=0.0, description="Cost per input token in USD.")
    cost_per_output_token: float = Field(..., ge=0.0, description="Cost per output token in USD.")
    quality_tier: int = Field(..., ge=1, le=3, description="Quality tier of the model (1, 2, or 3).")
    capabilities: list[ProviderCapability] = Field(default_factory=list)
    model_capabilities: dict[ProviderCapability, CapabilityState] = Field(default_factory=dict)


class ModelsResponse(BaseModel):
    """Response model for GET /v1/models."""

    model_config = ConfigDict(extra="ignore")

    models: list[ModelInfo] = Field(default_factory=list, description="List of registered model configurations.")


__all__ = [
    "CompletionRequest",
    "CompletionResponse",
    "ModelInfo",
    "ModelsResponse",
    "RoutingConfig",
    "Stats",
    "StatsResponse",
]
