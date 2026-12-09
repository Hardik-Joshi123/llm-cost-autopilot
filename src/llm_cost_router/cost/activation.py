"""Load optional operator-approved price schedules and execution facts."""

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from llm_cost_router.cost.pricing import (
    DEFAULT_PRICING,
    Name,
    PricingContext,
    PricingRecord,
    PricingRegistry,
    UTCDateTime,
)

ProviderId = Literal["openai", "anthropic", "gemini", "ollama"]


class ObservationActivation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    observation_id: Name
    record_id: Name
    approved_at: UTCDateTime
    effective_from: UTCDateTime
    effective_until: UTCDateTime | None = None

    def activate(self, base: PricingRegistry) -> PricingRecord:
        source = next((record for record in base.records if record.id == self.observation_id), None)
        if source is None or source.verification != "documented" or source.effective_from is not None:
            raise ValueError("Activation requires a documented, undated observation.")
        return PricingRecord.model_validate({
            **source.model_dump(),
            "id": self.record_id,
            "verification": "operator_configured",
            "observation_id": source.id,
            "application_approved_at": self.approved_at,
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
        })


class ExecutionPricing(BaseModel):
    """Facts the operator confirms for this adapter and requested native model."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    provider: ProviderId
    native_model: Name
    context: PricingContext

    @model_validator(mode="after")
    def validate_context(self) -> Self:
        if self.context.prompt_tokens is not None:
            raise ValueError("Prompt size is per inference and cannot be configured.")
        if self.context.execution == "operator_confirmed_local":
            if self.provider != "ollama" or any(self.context.dimensions):
                raise ValueError("Local-only context is reserved for trusted Ollama execution.")
        elif (
            self.context.execution != "cloud_api"
            or self.context.channel != "direct"
            or self.context.modality != "text"
            or any(value is None for value in self.context.dimensions)
        ):
            raise ValueError("Cloud contexts require explicit direct text API terms.")
        return self


class PricingConfiguration(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    activations: tuple[ObservationActivation, ...] = ()
    records: tuple[PricingRecord, ...] = ()
    executions: tuple[ExecutionPricing, ...] = ()

    @model_validator(mode="after")
    def validate_configuration(self) -> Self:
        for record in self.records:
            if (
                record.verification != "operator_configured" or record.application_approved_at is None
                or record.observation_id is not None
            ):
                raise ValueError("Explicit records require application approval and their own provenance.")
        keys = {(execution.provider, execution.native_model) for execution in self.executions}
        if len(keys) != len(self.executions):
            raise ValueError("Duplicate execution pricing context.")
        return self

    def build_registry(self, base: PricingRegistry = DEFAULT_PRICING) -> PricingRegistry:
        activated = tuple(activation.activate(base) for activation in self.activations)
        return PricingRegistry(records=base.records + activated + self.records)

    def context_for(self, provider: str, native_model: str) -> PricingContext:
        for execution in self.executions:
            if (execution.provider, execution.native_model) == (provider, native_model):
                return execution.context
        return PricingContext()


def load_pricing(path: Path | None) -> tuple[PricingConfiguration, PricingRegistry]:
    if path is None:
        return PricingConfiguration(), DEFAULT_PRICING
    try:
        config = PricingConfiguration.model_validate_json(path.read_bytes())
        return config, config.build_registry()
    except (OSError, ValidationError, ValueError):
        raise ValueError("Invalid operator pricing configuration.") from None
