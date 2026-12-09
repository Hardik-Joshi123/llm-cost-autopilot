"""Static model declarations and the gateway's supported request surfaces."""

from enum import Enum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator


class ProviderCapability(str, Enum):
    CHAT = "chat"
    COMPLETION = "completion"
    STREAMING = "streaming"
    SYSTEM_INSTRUCTION = "system_instruction"
    TEMPERATURE = "temperature"
    MAX_TOKENS = "max_tokens"
    STOP_SEQUENCES = "stop_sequences"
    JSON_MODE = "json_mode"
    TOOLS = "tools"
    VISION = "vision"


CapabilityState = Literal["supported", "unsupported", "unknown"]


class ModelCapabilities(BaseModel):
    """Unlisted capabilities are unknown and are never enabled implicitly."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    supported: frozenset[ProviderCapability] = frozenset()
    unsupported: frozenset[ProviderCapability] = frozenset()

    @model_validator(mode="after")
    def validate_declarations(self) -> Self:
        if self.supported & self.unsupported:
            raise ValueError("A model capability cannot be both supported and unsupported.")
        if ProviderCapability.STREAMING in self.supported and not self.supported & {
            ProviderCapability.CHAT, ProviderCapability.COMPLETION,
        }:
            raise ValueError("Streaming requires a declared text generation capability.")
        return self

    def state(self, feature: ProviderCapability) -> CapabilityState:
        if feature in self.supported:
            return "supported"
        if feature in self.unsupported:
            return "unsupported"
        return "unknown"


GATEWAY_CAPABILITIES = frozenset({
    ProviderCapability.CHAT, ProviderCapability.COMPLETION, ProviderCapability.SYSTEM_INSTRUCTION,
    ProviderCapability.TEMPERATURE, ProviderCapability.MAX_TOKENS, ProviderCapability.STOP_SEQUENCES,
    ProviderCapability.STREAMING,
})


def effective_capabilities(
    model: ModelCapabilities, adapter: set[ProviderCapability],
) -> frozenset[ProviderCapability]:
    return model.supported & adapter & GATEWAY_CAPABILITIES
