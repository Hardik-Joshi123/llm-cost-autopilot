"""Focused tests for the unified provider interface and data contracts.

Verifies:
- Abstract base class contract enforcement (complete vs. incomplete implementations)
- ProviderRequest schema validation, immutability, and rejection of invalid values
- ProviderResponse and TokenUsage contracts and serialization
- Capability declaration, querying, and enforcement of unsupported capabilities
- Complete ProviderError hierarchy integration and safe client details
- Asynchronous invocation, lifecycle resource management (__aenter__/__aexit__), and health checks
- Asynchronous timeout and cooperative cancellation semantics
- Future streaming extension point behavior
"""

import asyncio
import time
from typing import Any

import pytest
from pydantic import ValidationError

from llm_cost_router.core.exceptions import (
    ApplicationError,
    ProviderAuthenticationError,
    ProviderError,
    ProviderExecutionError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedCapabilityError,
    UnsupportedProviderError,
)
from llm_cost_router.providers.interface import (
    BaseProvider,
    ChatMessage,
    MessageRole,
    ProviderCapability,
    ProviderName,
    ProviderRequest,
    ProviderResponse,
    ProviderResponseChunk,
    TokenUsage,
)

pytestmark = [pytest.mark.unit, pytest.mark.providers]


# ==============================================================================
# Test Fixtures & Dummy Provider Implementations
# ==============================================================================


class ConcreteDummyProvider(BaseProvider):
    """Fully compliant mock provider implementing the BaseProvider contract."""

    def __init__(self, *, default_timeout: float = 30.0, capabilities: set[ProviderCapability] | None = None) -> None:
        super().__init__(default_timeout=default_timeout)
        self._capabilities = capabilities if capabilities is not None else {
            ProviderCapability.CHAT,
            ProviderCapability.COMPLETION,
            ProviderCapability.TEMPERATURE,
            ProviderCapability.MAX_TOKENS,
        }
        self.closed = False

    @property
    def provider_name(self) -> str:
        return "mock-dummy"

    def get_capabilities(self) -> set[ProviderCapability]:
        return self._capabilities

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        self.validate_request(request)
        start = time.monotonic()
        content = f"Echo: {request.get_effective_prompt()}"
        latency_ms = (time.monotonic() - start) * 1000

        return ProviderResponse(
            provider=self.provider_name,
            model=request.model,
            content=content,
            finish_reason="stop",
            usage=TokenUsage(
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
                raw_usage={"prompt_tokens": 10, "completion_tokens": 5},
            ),
            latency_ms=latency_ms,
            request_id=request.request_id,
            metadata={"mock_trace": "ok"},
            raw_response={"status": "success"},
        )

    async def aclose(self) -> None:
        self.closed = True


# ==============================================================================
# Contract & Abstraction Enforcement Tests
# ==============================================================================


def test_valid_provider_satisfies_contract() -> None:
    """Requirement 1: A valid provider implementation satisfies the contract."""
    provider = ConcreteDummyProvider(default_timeout=10.0)
    assert provider.provider_name == "mock-dummy"
    assert provider.default_timeout == 10.0
    assert provider.supports_capability(ProviderCapability.CHAT) is True
    assert provider.supports_capability(ProviderCapability.STREAMING) is False


def test_incomplete_implementation_rejected_at_instantiation() -> None:
    """Requirement 2: Incomplete implementations are rejected with TypeError."""

    # Missing provider_name property
    class MissingName(BaseProvider):
        def get_capabilities(self) -> set[ProviderCapability]:
            return set()

        async def complete(self, request: ProviderRequest) -> ProviderResponse:
            raise NotImplementedError

    with pytest.raises(TypeError) as exc_name:
        MissingName()  # type: ignore[abstract]
    assert "provider_name" in str(exc_name.value)

    # Missing get_capabilities method
    class MissingCapabilities(BaseProvider):
        @property
        def provider_name(self) -> str:
            return "incomplete"

        async def complete(self, request: ProviderRequest) -> ProviderResponse:
            raise NotImplementedError

    with pytest.raises(TypeError) as exc_caps:
        MissingCapabilities()  # type: ignore[abstract]
    assert "get_capabilities" in str(exc_caps.value)

    # Missing complete method
    class MissingComplete(BaseProvider):
        @property
        def provider_name(self) -> str:
            return "incomplete"

        def get_capabilities(self) -> set[ProviderCapability]:
            return set()

    with pytest.raises(TypeError) as exc_comp:
        MissingComplete()  # type: ignore[abstract]
    assert "complete" in str(exc_comp.value)


def test_provider_invalid_default_timeout_rejected() -> None:
    """Verify that BaseProvider rejects zero or negative default timeouts."""
    with pytest.raises(ValueError, match="default_timeout must be a positive float"):
        ConcreteDummyProvider(default_timeout=0.0)

    with pytest.raises(ValueError, match="default_timeout must be a positive float"):
        ConcreteDummyProvider(default_timeout=-5.0)


# ==============================================================================
# ProviderRequest Validation Tests
# ==============================================================================


def test_provider_request_valid_with_prompt_only() -> None:
    """Requirement 3: ProviderRequest validates valid inputs (plain prompt)."""
    req = ProviderRequest(model="gpt-4o", prompt="Hello world")
    assert req.model == "gpt-4o"
    assert req.prompt == "Hello world"
    assert req.messages is None
    assert req.get_effective_prompt() == "Hello world"
    messages = req.get_effective_messages()
    assert len(messages) == 1
    assert messages[0].role == MessageRole.USER
    assert messages[0].content == "Hello world"


def test_provider_request_valid_with_messages_only() -> None:
    """Requirement 3: ProviderRequest validates valid inputs (structured messages)."""
    chat_msgs = [
        ChatMessage(role=MessageRole.SYSTEM, content="You are a helpful assistant."),
        ChatMessage(role=MessageRole.USER, content="Explain quantum computing in one sentence."),
    ]
    req = ProviderRequest(model="claude-sonnet-5", messages=chat_msgs)
    assert req.model == "claude-sonnet-5"
    assert req.prompt is None
    assert req.messages == chat_msgs
    assert req.get_effective_messages() == chat_msgs
    prompt = req.get_effective_prompt()
    assert "system: You are a helpful assistant." in prompt
    assert "user: Explain quantum computing in one sentence." in prompt


def test_provider_request_full_optional_parameters() -> None:
    """Requirement 3 & 5: ProviderRequest with comprehensive optional parameters."""
    req = ProviderRequest(
        model="gemini-3-flash",
        prompt="Tell a joke",
        system_instruction="Be hilarious and brief.",
        temperature=0.8,
        max_tokens=256,
        stop_sequences=["\n", "DONE"],
        request_id="req-test-1234",
        trace_id="trace-test-5678",
        timeout=12.5,
        metadata={"user": "admin", "department": "engineering"},
        extra_params={"top_p": 0.95, "seed": 42},
    )
    assert req.model == "gemini-3-flash"
    assert req.system_instruction == "Be hilarious and brief."
    assert req.temperature == 0.8
    assert req.max_tokens == 256
    assert req.stop_sequences == ["\n", "DONE"]
    assert req.request_id == "req-test-1234"
    assert req.trace_id == "trace-test-5678"
    assert req.timeout == 12.5
    assert req.metadata == {"user": "admin", "department": "engineering"}
    assert req.extra_params == {"top_p": 0.95, "seed": 42}


@pytest.mark.parametrize(
    "invalid_kwargs,expected_match",
    [
        ({"model": "", "prompt": "Hi"}, "String should have at least 1 character"),
        ({"model": "   ", "prompt": "Hi"}, "Model must not be empty or blank"),
        ({"model": "gpt-4o"}, "requires at least one of non-blank 'prompt' or non-empty 'messages'"),
        ({"model": "gpt-4o", "prompt": ""}, "Prompt must not be empty or blank"),
        ({"model": "gpt-4o", "prompt": "   "}, "Prompt must not be empty or blank"),
        ({"model": "gpt-4o", "messages": []}, "requires at least one of non-blank 'prompt' or non-empty 'messages'"),
        ({"model": "gpt-4o", "prompt": "Hi", "temperature": -0.1}, "Input should be greater than or equal to 0"),
        ({"model": "gpt-4o", "prompt": "Hi", "temperature": 2.1}, "Input should be less than or equal to 2"),
        ({"model": "gpt-4o", "prompt": "Hi", "max_tokens": 0}, "Input should be greater than 0"),
        ({"model": "gpt-4o", "prompt": "Hi", "max_tokens": -5}, "Input should be greater than 0"),
        ({"model": "gpt-4o", "prompt": "Hi", "stop_sequences": []}, "stop_sequences list cannot be empty"),
        ({"model": "gpt-4o", "prompt": "Hi", "stop_sequences": ["valid", ""]}, "Stop sequence elements must be non-empty"),
        ({"model": "gpt-4o", "prompt": "Hi", "stop_sequences": [""]}, "Stop sequence elements must be non-empty"),
        ({"model": "gpt-4o", "prompt": "Hi", "timeout": 0.0}, "Input should be greater than 0"),
        ({"model": "gpt-4o", "prompt": "Hi", "timeout": -10.0}, "Input should be greater than 0"),
        ({"model": "gpt-4o", "prompt": "Hi", "unknown_field": "disallowed"}, "Extra inputs are not permitted"),
    ],
)
def test_provider_request_invalid_values_rejected(invalid_kwargs: dict[str, Any], expected_match: str) -> None:
    """Requirement 4: Invalid request values are rejected with descriptive validation errors."""
    with pytest.raises(ValidationError, match=expected_match):
        ProviderRequest(**invalid_kwargs)


def test_chat_message_validation() -> None:
    """Verify ChatMessage validation rules and immutability."""
    msg = ChatMessage(role=MessageRole.USER, content="Hello", name="alice")
    assert msg.role == MessageRole.USER
    assert msg.content == "Hello"
    assert msg.name == "alice"

    with pytest.raises(ValidationError, match="ChatMessage content must not be empty or blank"):
        ChatMessage(role=MessageRole.USER, content="   ")

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ChatMessage(role=MessageRole.USER, content="Hello", extra_untrusted="forbidden")  # type: ignore[call-arg]

    # Immutability
    with pytest.raises(ValidationError):
        msg.content = "New content"  # type: ignore[misc]


def test_provider_request_immutability() -> None:
    """Verify that ProviderRequest instances are immutable (frozen)."""
    req = ProviderRequest(model="gpt-4o", prompt="Immutable test")
    with pytest.raises(ValidationError):
        req.model = "different-model"  # type: ignore[misc]


# ==============================================================================
# Provider Identity & Enums Tests
# ==============================================================================


def test_provider_identity_constants() -> None:
    """Requirement 6: Provider identity is represented consistently."""
    assert ProviderName.OPENAI == "openai"
    assert ProviderName.ANTHROPIC == "anthropic"
    assert ProviderName.GEMINI == "gemini"
    assert ProviderName.OLLAMA == "ollama"

    assert ProviderCapability.CHAT == "chat"
    assert ProviderCapability.COMPLETION == "completion"
    assert ProviderCapability.STREAMING == "streaming"
    assert ProviderCapability.SYSTEM_INSTRUCTION == "system_instruction"
    assert ProviderCapability.TEMPERATURE == "temperature"
    assert ProviderCapability.MAX_TOKENS == "max_tokens"
    assert ProviderCapability.STOP_SEQUENCES == "stop_sequences"
    assert ProviderCapability.JSON_MODE == "json_mode"
    assert ProviderCapability.TOOLS == "tools"
    assert ProviderCapability.VISION == "vision"


# ==============================================================================
# Capability Checking & Unsupported Capability Enforcement
# ==============================================================================


def test_unsupported_capabilities_rejected_by_validate_request() -> None:
    """Requirement 9: Unsupported capabilities are not silently accepted."""
    limited_provider = ConcreteDummyProvider(
        capabilities={ProviderCapability.CHAT, ProviderCapability.COMPLETION}
    )

    # System instruction unsupported
    req_sys = ProviderRequest(model="test-model", prompt="Hi", system_instruction="Act like an expert")
    with pytest.raises(UnsupportedCapabilityError) as exc_sys:
        limited_provider.validate_request(req_sys)
    assert exc_sys.value.error_code == "UNSUPPORTED_CAPABILITY"
    assert exc_sys.value.http_status == 400
    assert "does not support system instructions" in exc_sys.value.message

    # Stop sequences unsupported
    req_stop = ProviderRequest(model="test-model", prompt="Hi", stop_sequences=["STOP"])
    with pytest.raises(UnsupportedCapabilityError) as exc_stop:
        limited_provider.validate_request(req_stop)
    assert exc_stop.value.error_code == "UNSUPPORTED_CAPABILITY"
    assert "does not support stop sequences" in exc_stop.value.message

    # Temperature unsupported
    req_temp = ProviderRequest(model="test-model", prompt="Hi", temperature=0.5)
    with pytest.raises(UnsupportedCapabilityError) as exc_temp:
        limited_provider.validate_request(req_temp)
    assert "does not support temperature configuration" in exc_temp.value.message

    # Max tokens unsupported
    req_tokens = ProviderRequest(model="test-model", prompt="Hi", max_tokens=100)
    with pytest.raises(UnsupportedCapabilityError) as exc_tokens:
        limited_provider.validate_request(req_tokens)
    assert "does not support max_tokens configuration" in exc_tokens.value.message


# ==============================================================================
# Provider Result Contract Tests
# ==============================================================================


def test_provider_response_conforms_to_contract() -> None:
    """Requirement 7: Provider results conform to the defined contract."""
    usage = TokenUsage(input_tokens=12, output_tokens=8, total_tokens=20, raw_usage={"prompt": 12})
    assert usage.effective_total_tokens == 20

    resp = ProviderResponse(
        provider="openai",
        model="gpt-4o",
        content="Response text",
        finish_reason="stop",
        usage=usage,
        latency_ms=145.2,
        request_id="req-999",
        metadata={"system_fingerprint": "fp_abc123"},
        raw_response={"internal_key": "raw_val"},
    )
    assert resp.provider == "openai"
    assert resp.model == "gpt-4o"
    assert resp.content == "Response text"
    assert resp.finish_reason == "stop"
    assert resp.usage is not None
    assert resp.usage.input_tokens == 12
    assert resp.usage.output_tokens == 8
    assert resp.latency_ms == 145.2
    assert resp.request_id == "req-999"
    assert resp.metadata["system_fingerprint"] == "fp_abc123"

    # raw_response is excluded from serialization to ensure credentials/internals are not exposed
    dumped = resp.model_dump()
    assert "raw_response" not in dumped


def test_token_usage_effective_total_fallback() -> None:
    """Verify TokenUsage computes total tokens from input and output tokens when total is omitted."""
    usage = TokenUsage(input_tokens=15, output_tokens=25)
    assert usage.total_tokens is None
    assert usage.effective_total_tokens == 40


# ==============================================================================
# Provider Error Hierarchy & Problem Details Tests
# ==============================================================================


def test_provider_error_categories_and_safe_details() -> None:
    """Requirement 8: Provider errors preserve meaningful categories and safe public details."""
    cases = [
        (ProviderError, 502, "PROVIDER_ERROR", "An upstream model provider error occurred."),
        (ProviderRequestError, 502, "PROVIDER_REQUEST_FAILED", "Upstream model provider request failed."),
        (UnsupportedProviderError, 502, "UNSUPPORTED_PROVIDER", "The requested model provider is not supported."),
        (ProviderAuthenticationError, 502, "PROVIDER_AUTHENTICATION_ERROR", "Upstream model provider authentication failed."),
        (ProviderRateLimitError, 429, "PROVIDER_RATE_LIMIT_EXCEEDED", "Upstream model provider rate limit exceeded."),
        (ProviderTimeoutError, 504, "PROVIDER_TIMEOUT", "Upstream model provider request timed out."),
        (ProviderUnavailableError, 503, "PROVIDER_UNAVAILABLE", "Upstream model provider is temporarily unavailable."),
        (ProviderInvalidRequestError, 400, "PROVIDER_INVALID_REQUEST", "Invalid request sent to model provider."),
        (UnsupportedCapabilityError, 400, "UNSUPPORTED_CAPABILITY", "The requested model capability is not supported by the provider."),
        (ProviderExecutionError, 502, "PROVIDER_EXECUTION_ERROR", "Upstream model provider encountered an internal execution error."),
    ]

    for exc_cls, expected_status, expected_code, expected_detail in cases:
        sensitive_internal = f"Internal secret sk-test-key-12345 in {exc_cls.__name__}"
        err = exc_cls(sensitive_internal, context={"provider": "test_provider"})

        assert isinstance(err, ApplicationError)
        assert isinstance(err, ProviderError)
        assert err.http_status == expected_status
        assert err.error_code == expected_code
        # Client-facing message must be safe by construction and not leak the internal secret
        assert err.client_detail == expected_detail
        assert "sk-test-key" not in err.client_detail

        problem = err.to_problem_details("/v1/completions")
        assert problem["status"] == expected_status
        assert problem["error_code"] == expected_code
        assert problem["detail"] == expected_detail
        assert "sk-test-key" not in str(problem)


# ==============================================================================
# Async Invocation & Lifecycle Tests
# ==============================================================================


@pytest.mark.asyncio
async def test_async_completion_invocation() -> None:
    """Requirement 10: Async invocation semantics are consistent."""
    provider = ConcreteDummyProvider()
    req = ProviderRequest(model="mock-model", prompt="Async test prompt", request_id="async-req-1")

    resp = await provider.complete(req)
    assert resp.provider == "mock-dummy"
    assert resp.model == "mock-model"
    assert resp.content == "Echo: Async test prompt"
    assert resp.request_id == "async-req-1"
    assert resp.latency_ms >= 0.0


@pytest.mark.asyncio
async def test_async_lifecycle_and_resource_cleanup() -> None:
    """Requirement 10: Async context manager properly invokes aclose on exit."""
    async with ConcreteDummyProvider() as provider:
        assert provider.closed is False
        health = await provider.check_health()
        assert health is True

    assert provider.closed is True


# ==============================================================================
# Timeout and Cancellation Semantics Tests
# ==============================================================================


@pytest.mark.asyncio
async def test_execute_with_timeout_success() -> None:
    """Requirement 11: Invocation completes successfully when finished within timeout."""
    provider = ConcreteDummyProvider(default_timeout=5.0)
    req = ProviderRequest(model="mock-model", prompt="Fast prompt")

    async def fast_coro() -> ProviderResponse:
        return ProviderResponse(
            provider="mock-dummy",
            model=req.model,
            content="Fast result",
        )

    result = await provider.execute_with_timeout(req, fast_coro)
    assert result.content == "Fast result"


@pytest.mark.asyncio
async def test_execute_with_timeout_triggers_provider_timeout_error() -> None:
    """Requirement 11: execute_with_timeout translates TimeoutError into ProviderTimeoutError."""
    provider = ConcreteDummyProvider(default_timeout=0.05)
    req = ProviderRequest(model="mock-model", prompt="Slow prompt", request_id="timeout-req-1")

    async def slow_coro() -> ProviderResponse:
        await asyncio.sleep(0.5)
        return ProviderResponse(provider="mock-dummy", model="mock-model", content="Never returned")

    with pytest.raises(ProviderTimeoutError) as exc_info:
        await provider.execute_with_timeout(req, slow_coro)

    err = exc_info.value
    assert err.error_code == "PROVIDER_TIMEOUT"
    assert err.http_status == 504
    assert "timed out after" in err.message
    assert err.context["provider"] == "mock-dummy"
    assert err.context["request_id"] == "timeout-req-1"


@pytest.mark.asyncio
async def test_execute_with_timeout_respects_request_override() -> None:
    """Requirement 11: Request-level timeout overrides provider default timeout."""
    provider = ConcreteDummyProvider(default_timeout=10.0)
    # Override with a 50ms timeout
    req = ProviderRequest(model="mock-model", prompt="Override slow prompt", timeout=0.05)

    assert provider.get_effective_timeout(req) == 0.05

    async def slow_coro() -> ProviderResponse:
        await asyncio.sleep(0.5)
        return ProviderResponse(provider="mock-dummy", model="mock-model", content="Never returned")

    with pytest.raises(ProviderTimeoutError):
        await provider.execute_with_timeout(req, slow_coro)


@pytest.mark.asyncio
async def test_execute_with_timeout_preserves_cooperative_cancellation() -> None:
    """Requirement 11: Cooperative cancellation via asyncio.CancelledError is not swallowed."""
    provider = ConcreteDummyProvider(default_timeout=5.0)
    req = ProviderRequest(model="mock-model", prompt="Cancel test")

    async def cancelled_coro() -> ProviderResponse:
        raise asyncio.CancelledError("Task was cancelled")

    with pytest.raises(asyncio.CancelledError):
        await provider.execute_with_timeout(req, cancelled_coro)


# ==============================================================================
# Streaming Extension Point Tests (Phase 2 Future Compatibility)
# ==============================================================================


@pytest.mark.asyncio
async def test_streaming_extension_point_unsupported_by_default() -> None:
    """Requirement 9 & Future compatibility: BaseProvider.stream raises UnsupportedCapabilityError when STREAMING absent."""
    provider = ConcreteDummyProvider(capabilities={ProviderCapability.CHAT})
    req = ProviderRequest(model="mock-model", prompt="Stream test")

    with pytest.raises(UnsupportedCapabilityError, match="does not support streaming completions"):
        async for _ in provider.stream(req):
            pass


@pytest.mark.asyncio
async def test_streaming_extension_point_not_implemented_when_capability_declared() -> None:
    """Future compatibility: Stream raises NotImplementedError if capability is declared but method not overridden."""
    provider = ConcreteDummyProvider(capabilities={ProviderCapability.CHAT, ProviderCapability.STREAMING})
    req = ProviderRequest(model="mock-model", prompt="Stream test")

    with pytest.raises(NotImplementedError, match="Streaming completions are not yet implemented"):
        async for _ in provider.stream(req):
            pass


def test_provider_response_chunk_schema() -> None:
    """Future compatibility: ProviderResponseChunk contract validates correctly."""
    chunk = ProviderResponseChunk(delta="Hello ", index=0)
    assert chunk.delta == "Hello "
    assert chunk.finish_reason is None
    assert chunk.index == 0

    terminal_chunk = ProviderResponseChunk(
        delta="",
        finish_reason="stop",
        index=1,
        usage=TokenUsage(input_tokens=5, output_tokens=1, total_tokens=6),
    )
    assert terminal_chunk.finish_reason == "stop"
    assert terminal_chunk.usage is not None
    assert terminal_chunk.usage.total_tokens == 6
