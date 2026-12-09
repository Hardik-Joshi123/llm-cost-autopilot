"""Unified provider interface and data contracts for LLM Cost Autopilot gateway.

Establishes a provider-neutral, strongly-typed asynchronous contract for submitting
LLM requests and receiving responses across OpenAI, Anthropic, Gemini, and Ollama.
Maintains clear boundaries between common requirements and provider-specific capabilities.
"""

from abc import ABC, abstractmethod
import asyncio
from collections.abc import AsyncGenerator, Callable, Coroutine
from enum import Enum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from llm_cost_router.core.exceptions import (
    ProviderTimeoutError,
    UnsupportedCapabilityError,
)
from llm_cost_router.models.capabilities import ProviderCapability


class ProviderName(str, Enum):
    """Canonical identifiers for supported LLM providers."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    OLLAMA = "ollama"


class MessageRole(str, Enum):
    """Role of a message author in a conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    """Provider-neutral chat message representation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: MessageRole = Field(..., description="Role of the message sender.")
    content: str = Field(..., min_length=1, description="Text content of the message.")
    name: str | None = Field(default=None, description="Optional author name identifier.")

    @field_validator("content")
    @classmethod
    def validate_content_not_blank(cls, v: str) -> str:
        """Reject empty or whitespace-only message contents."""
        if not v or not v.strip():
            raise ValueError("ChatMessage content must not be empty or blank.")
        return v


class ProviderRequest(BaseModel):
    """Provider-neutral request contract for LLM completions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(..., min_length=1, description="Target model identifier (e.g. gpt-4o, claude-sonnet-5).")
    prompt: str | None = Field(default=None, description="Plain text prompt input.")
    messages: list[ChatMessage] | None = Field(default=None, description="Structured chat conversation messages.")
    system_instruction: str | None = Field(default=None, description="Optional system-level instruction.")
    temperature: float | None = Field(default=None, ge=0.0, le=2.0, description="Sampling temperature between 0.0 and 2.0.")
    max_tokens: int | None = Field(default=None, gt=0, description="Maximum number of tokens to generate.")
    stop_sequences: list[str] | None = Field(default=None, max_length=16, description="Optional stop sequence strings.")
    request_id: str | None = Field(default=None, description="Correlation / request identifier for tracing.")
    trace_id: str | None = Field(default=None, description="Distributed trace identifier.")
    timeout: float | None = Field(default=None, gt=0.0, description="Request-level execution timeout override in seconds.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Arbitrary caller or routing metadata.")
    extra_params: dict[str, Any] = Field(default_factory=dict, description="Provider-specific optional parameters.")

    @field_validator("model")
    @classmethod
    def validate_model_not_blank(cls, v: str) -> str:
        """Reject empty or whitespace-only model names."""
        if not v or not v.strip():
            raise ValueError("Model must not be empty or blank.")
        return v.strip()

    @field_validator("stop_sequences")
    @classmethod
    def validate_stop_sequences(cls, v: list[str] | None) -> list[str] | None:
        """Ensure stop sequences are non-empty and contain valid non-empty strings."""
        if v is not None:
            if not v:
                raise ValueError("stop_sequences list cannot be empty when provided.")
            for seq in v:
                if not isinstance(seq, str) or len(seq) == 0:
                    raise ValueError("Stop sequence elements must be non-empty strings.")
        return v

    @model_validator(mode="after")
    def validate_prompt_or_messages(self) -> Self:
        """Ensure that at least one of prompt or messages is provided and valid."""
        if self.prompt is not None and not self.prompt.strip():
            raise ValueError("Prompt must not be empty or blank.")

        has_prompt = self.prompt is not None and bool(self.prompt.strip())
        has_messages = self.messages is not None and len(self.messages) > 0

        if not has_prompt and not has_messages:
            raise ValueError(
                "ProviderRequest requires at least one of non-blank 'prompt' or non-empty 'messages'."
            )
        return self

    def get_effective_messages(self) -> list[ChatMessage]:
        """Return structured chat messages, wrapping a plain text prompt if necessary."""
        if self.messages is not None and len(self.messages) > 0:
            return list(self.messages)
        if self.prompt is not None:
            return [ChatMessage(role=MessageRole.USER, content=self.prompt)]
        return []

    def get_effective_prompt(self) -> str:
        """Return a plain text prompt, concatenating messages if prompt was not directly provided."""
        if self.prompt is not None:
            return self.prompt
        if self.messages:
            return "\n".join(f"{m.role.value}: {m.content}" for m in self.messages)
        return ""


class TokenUsage(BaseModel):
    """Raw and normalized token usage information from an LLM provider."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    input_tokens: int | None = Field(default=None, strict=True, ge=0, description="Provider-native prompt count.")
    output_tokens: int | None = Field(default=None, strict=True, ge=0, description="Provider-native output count.")
    total_tokens: int | None = Field(default=None, strict=True, ge=0)
    total_source: Literal["reported", "derived", "unknown"] | None = None
    input_tokens_total: int | None = Field(default=None, strict=True, ge=0, description="Prompt count including cache.")
    raw_usage: dict[str, Any] = Field(default_factory=dict, description="Unnormalized provider usage dictionary.")

    @property
    def effective_total_tokens(self) -> int | None:
        """Return the known total, with a sum fallback for older manually built objects."""
        if self.total_tokens is not None:
            return self.total_tokens
        if self.total_source is None and self.input_tokens is not None and self.output_tokens is not None:
            return self.input_tokens + self.output_tokens
        return None


class ProviderResponse(BaseModel):
    """Provider-neutral result contract returned by an LLM adapter."""

    model_config = ConfigDict(extra="ignore")

    provider: str = Field(..., min_length=1, description="Name of the provider that served the request.")
    model: str = Field(..., min_length=1, description="Model identifier that served the request.")
    reported_model: str | None = Field(default=None, exclude=True)
    content: str = Field(..., description="Generated completion text content.")
    finish_reason: str | None = Field(default=None, description="Completion finish reason (e.g. stop, length).")
    usage: TokenUsage | None = Field(default=None, description="Token usage details.")
    latency_ms: float = Field(default=0.0, ge=0.0, description="Execution latency in milliseconds.")
    request_id: str | None = Field(default=None, description="Correlation request ID matching the request.")
    trace_id: str | None = Field(default=None, description="Application trace identifier matching the request.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Provider-specific response metadata.")
    raw_response: Any | None = Field(
        default=None,
        exclude=True,
        description="Raw provider response object, excluded from serialization.",
    )


Outcome = Literal["completed", "truncated", "blocked", "empty", "incomplete", "non_text", "no_candidates"]


class ProviderResponseChunk(BaseModel):
    """Ordered delta or terminal state from a single upstream generation."""

    model_config = ConfigDict(extra="ignore")

    delta: str = Field(default="", description="Incremental text content in this chunk.")
    finish_reason: str | None = Field(default=None, description="Termination reason if this is the final chunk.")
    index: int = Field(default=0, ge=0, description="Sequence index of the stream chunk.")
    usage: TokenUsage | None = Field(default=None, description="Terminal token usage if supplied in final chunk.")
    provider: str | None = None
    model: str | None = None
    reported_model: str | None = Field(default=None, exclude=True)
    provider_response_id: str | None = Field(default=None, exclude=True)
    request_id: str | None = None
    trace_id: str | None = None
    terminal: bool = False
    outcome: Outcome | None = None
    latency_ms: float | None = Field(default=None, ge=0)


class BaseProvider(ABC):
    """Abstract base class defining the unified provider adapter contract."""

    def __init__(
        self,
        *,
        default_timeout: float = 30.0,
    ) -> None:
        if default_timeout <= 0.0:
            raise ValueError("default_timeout must be a positive float greater than 0.")
        self.default_timeout = default_timeout

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the canonical provider identifier (e.g. 'openai', 'anthropic', 'gemini', 'ollama')."""
        ...

    @abstractmethod
    def get_capabilities(self) -> set[ProviderCapability]:
        """Return the set of capabilities supported by this provider adapter."""
        ...

    def supports_capability(self, capability: ProviderCapability) -> bool:
        """Check whether this provider supports a specific capability."""
        return capability in self.get_capabilities()

    def validate_request(self, request: ProviderRequest) -> None:
        """Validate that the request does not demand capabilities unsupported by this provider.

        Raises UnsupportedCapabilityError if a requested feature is not supported.
        """
        caps = self.get_capabilities()
        if request.system_instruction is not None and ProviderCapability.SYSTEM_INSTRUCTION not in caps:
            raise UnsupportedCapabilityError(
                f"Provider '{self.provider_name}' does not support system instructions.",
                context={"provider": self.provider_name, "capability": ProviderCapability.SYSTEM_INSTRUCTION.value},
            )
        if request.stop_sequences and ProviderCapability.STOP_SEQUENCES not in caps:
            raise UnsupportedCapabilityError(
                f"Provider '{self.provider_name}' does not support stop sequences.",
                context={"provider": self.provider_name, "capability": ProviderCapability.STOP_SEQUENCES.value},
            )
        if request.temperature is not None and ProviderCapability.TEMPERATURE not in caps:
            raise UnsupportedCapabilityError(
                f"Provider '{self.provider_name}' does not support temperature configuration.",
                context={"provider": self.provider_name, "capability": ProviderCapability.TEMPERATURE.value},
            )
        if request.max_tokens is not None and ProviderCapability.MAX_TOKENS not in caps:
            raise UnsupportedCapabilityError(
                f"Provider '{self.provider_name}' does not support max_tokens configuration.",
                context={"provider": self.provider_name, "capability": ProviderCapability.MAX_TOKENS.value},
            )

    def get_effective_timeout(self, request: ProviderRequest) -> float:
        """Determine the effective timeout for a request, respecting request-level overrides."""
        return request.timeout if request.timeout is not None else self.default_timeout

    async def execute_with_timeout(
        self,
        request: ProviderRequest,
        coro_fn: Callable[[], Coroutine[Any, Any, ProviderResponse]],
    ) -> ProviderResponse:
        """Execute a provider invocation coroutine under an enforced asynchronous timeout.

        Translates TimeoutError into ProviderTimeoutError and preserves cooperative cancellation.
        """
        timeout_secs = self.get_effective_timeout(request)
        try:
            async with asyncio.timeout(timeout_secs):
                return await coro_fn()
        except TimeoutError as exc:
            raise ProviderTimeoutError(
                f"Provider '{self.provider_name}' request timed out after {timeout_secs:.2f}s",
                context={
                    "provider": self.provider_name,
                    "model": request.model,
                    "timeout_seconds": timeout_secs,
                    "request_id": request.request_id,
                },
            ) from exc

    @property
    def supports_accounted_retry(self) -> bool:
        """Whether the adapter controls its underlying transport retry policy."""
        return False

    @abstractmethod
    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        """Execute an LLM completion asynchronously against the upstream provider.

        Must adhere to request timeout, validate capabilities, and map upstream
        exceptions to the unified ProviderError hierarchy.
        """
        ...

    async def stream(self, request: ProviderRequest) -> AsyncGenerator[ProviderResponseChunk, None]:
        """Execute a streaming LLM completion asynchronously against the provider.

        Default implementation raises UnsupportedCapabilityError for adapters that
        do not implement streaming (extension point for T026).
        """
        if not self.supports_capability(ProviderCapability.STREAMING):
            raise UnsupportedCapabilityError(
                f"Provider '{self.provider_name}' does not support streaming completions.",
                context={"provider": self.provider_name, "capability": ProviderCapability.STREAMING.value},
            )
        raise NotImplementedError(
            f"Streaming completions are not yet implemented for provider '{self.provider_name}'."
        )
        yield  # type: ignore[unreachable]

    async def check_health(self) -> bool:
        """Check whether the upstream provider service is reachable and functional."""
        return True

    async def aclose(self) -> None:
        """Close underlying HTTP client or connection resources."""
        pass

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        async with asyncio.timeout(5):
            await self.aclose()


__all__ = [
    "BaseProvider",
    "ChatMessage",
    "MessageRole",
    "ProviderCapability",
    "ProviderName",
    "ProviderRequest",
    "ProviderResponse",
    "ProviderResponseChunk",
    "TokenUsage",
]
