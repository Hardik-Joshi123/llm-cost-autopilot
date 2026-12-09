from enum import IntEnum
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from llm_cost_router.core.exceptions import ProviderRequestError, UnsupportedProviderError
from llm_cost_router.models.capabilities import ModelCapabilities, ProviderCapability


class Tier(IntEnum):
    TIER_1 = 1
    TIER_2 = 2
    TIER_3 = 3


class ModelConfig(BaseModel):
    model_config = {"frozen": True}

    id: str = Field(pattern=r"\S")
    provider: str = Field(pattern=r"\S")
    provider_model_name: str = Field(pattern=r"\S")
    cost_per_input_token: float
    cost_per_output_token: float
    avg_latency_ms: float | None = None
    quality_tier: Tier
    max_output_tokens: int | None = Field(default=None, strict=True, gt=0)
    model_revision: str | None = Field(default=None, pattern=r"^\S+$")
    context_window_tokens: int | None = Field(default=None, strict=True, gt=0)
    context_window_scope: Literal["input", "input_and_output"] | None = None
    enabled: bool = True
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)

    @model_validator(mode="after")
    def validate_provider_declaration(self) -> Self:
        if (self.context_window_tokens is None) != (self.context_window_scope is None):
            raise ValueError("Context window metadata requires both a cap and a scope.")
        if self.capabilities.supported and self.provider not in {"openai", "anthropic", "gemini", "ollama"}:
            raise ValueError("Capability declarations require a configured provider type.")
        if self.provider == "anthropic" and ProviderCapability.TEMPERATURE in self.capabilities.supported:
            raise ValueError("The current Anthropic Messages integration cannot support temperature.")
        return self


class Response(BaseModel):
    output_text: str
    model_id: str
    provider: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    raw_finish_reason: str | None = None


__all__ = [
    "Tier",
    "ModelConfig",
    "Response",
    "ProviderRequestError",
    "UnsupportedProviderError",
]
