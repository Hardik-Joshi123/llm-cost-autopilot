"""Focused unit and contract tests for the OpenAIAdapter.

Covers all 25 specific test requirements from T019:
1. Valid adapter initialization.
2. Missing API credentials.
3. Correct model selection.
4. Prompt-only request translation.
5. Multi-message request translation.
6. System instruction handling (standard vs. reasoning models).
7. Supported generation parameters (temperature, max_tokens/max_completion_tokens, stop).
8. Unsupported parameter rejection (temperature customization on reasoning models).
9. Successful response normalization (content, finish_reason, latency).
10. Missing or incomplete usage information handling without inventing counts.
11. Actual returned model identity handling.
12. Finish reason mapping.
13. Authentication error mapping.
14. Upstream invalid-request mapping (HTTP 502).
15. Rate-limit mapping (HTTP 429).
16. Timeout mapping (HTTP 504).
17. Connection failure mapping (HTTP 502).
18. Provider unavailable mapping (HTTP 503).
19. Unknown upstream failure mapping (HTTP 502).
20. Safe exception messages and secret redaction.
21. Async context management and cleanup (aclose).
22. Request timeout override.
23. Cooperative cancellation preservation (asyncio.CancelledError).
24. No network call during import or initialization.
25. No hidden duplicate calls or retries (max_retries=0).
"""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
from openai import AsyncOpenAI
import pytest

from llm_cost_router.core.exceptions import (
    ProviderAuthenticationError,
    ProviderExecutionError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedCapabilityError,
)
from llm_cost_router.providers.interface import (
    ChatMessage,
    MessageRole,
    ProviderCapability,
    ProviderRequest,
    ProviderResponse,
)
from llm_cost_router.providers.openai_adapter import OPENAI_RESERVED_PARAMS, OpenAIAdapter
from llm_cost_router.settings import get_settings

pytestmark = [pytest.mark.unit, pytest.mark.providers]


# ==============================================================================
# Helper Factories
# ==============================================================================


def _dummy_http_response(status_code: int = 400) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
    )


def _get_await_kwargs(mock_async_func: Any) -> dict[str, Any]:
    call_args = mock_async_func.await_args
    assert call_args is not None
    return call_args.kwargs  # type: ignore[no-any-return]


def _fake_chat_completion(
    content: str = "Test response",
    model: str = "gpt-4o-2024-08-06",
    finish_reason: str = "stop",
    prompt_tokens: int | None = 10,
    completion_tokens: int | None = 5,
    total_tokens: int | None = 15,
    response_id: str = "chatcmpl-test-123",
    system_fingerprint: str | None = "fp_test_123",
) -> SimpleNamespace:
    usage = None
    if prompt_tokens is not None or completion_tokens is not None or total_tokens is not None:
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    choice = SimpleNamespace(
        message=SimpleNamespace(content=content, role="assistant"),
        finish_reason=finish_reason,
        index=0,
    )
    return SimpleNamespace(
        id=response_id,
        model=model,
        choices=[choice],
        usage=usage,
        system_fingerprint=system_fingerprint,
    )


# ==============================================================================
# Initialization & Credential Tests
# ==============================================================================


def test_openai_adapter_initialization_explicit() -> None:
    """Requirement 1: Valid adapter initialization with explicit parameters."""
    adapter = OpenAIAdapter(
        api_key="sk-explicit-test-key",
        base_url="https://custom.openai.endpoint/v1",
        organization="org-test-123",
        default_timeout=25.0,
    )
    assert adapter.provider_name == "openai"
    assert adapter.default_timeout == 25.0
    assert adapter._api_key == "sk-explicit-test-key"
    assert adapter._base_url == "https://custom.openai.endpoint/v1"
    assert adapter._organization == "org-test-123"

    # Client is lazily created and configured with max_retries=0
    client = adapter._get_client()
    assert isinstance(client, AsyncOpenAI)
    assert client.max_retries == 0


def test_openai_adapter_initialization_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Requirement 1: Valid adapter initialization reading key from settings."""
    monkeypatch.setattr("llm_cost_router.settings.OPENAI_API_KEY", "sk-settings-key")
    adapter = OpenAIAdapter()
    assert adapter._api_key == "sk-settings-key"


def test_openai_adapter_missing_credentials_raises_on_complete(monkeypatch: pytest.MonkeyPatch) -> None:
    """Requirement 2: Missing API credentials cleanly raises ProviderAuthenticationError on complete."""
    monkeypatch.setattr("llm_cost_router.settings.OPENAI_API_KEY", None)
    adapter = OpenAIAdapter(api_key=None)

    req = ProviderRequest(model="gpt-4o", prompt="Hello")
    with pytest.raises(ProviderAuthenticationError, match="OpenAI API key is missing"):
        asyncio.run(adapter.complete(req))


def test_openai_adapter_no_network_call_on_import_or_init() -> None:
    """Requirement 24: Module import and adapter initialization perform zero network calls."""
    with patch("httpx.AsyncClient.send") as mock_send:
        adapter = OpenAIAdapter(api_key="sk-test-key")
        assert adapter is not None
        mock_send.assert_not_called()


# ==============================================================================
# Capability Declaration Tests
# ==============================================================================


def test_openai_adapter_capabilities() -> None:
    """Requirement 6 & 8: Adapter accurately advertises supported capabilities."""
    adapter = OpenAIAdapter(api_key="sk-test-key")
    caps = adapter.get_capabilities()

    assert ProviderCapability.CHAT in caps
    assert ProviderCapability.COMPLETION in caps
    assert ProviderCapability.SYSTEM_INSTRUCTION in caps
    assert ProviderCapability.TEMPERATURE in caps
    assert ProviderCapability.MAX_TOKENS in caps
    assert ProviderCapability.STOP_SEQUENCES in caps

    assert ProviderCapability.STREAMING in caps
    assert adapter.supports_capability(ProviderCapability.STREAMING) is True


# ==============================================================================
# Request Translation Tests
# ==============================================================================


@pytest.mark.asyncio
async def test_request_translation_prompt_only() -> None:
    """Requirement 3 & 4: Correct model selection and prompt-only translation."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_fake_chat_completion())

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(model="gpt-4o-mini", prompt="Translate hello to Spanish")

    await adapter.complete(req)

    mock_client.chat.completions.create.assert_awaited_once()
    kwargs = _get_await_kwargs(mock_client.chat.completions.create)
    assert kwargs["model"] == "gpt-4o-mini"
    assert kwargs["messages"] == [{"role": "user", "content": "Translate hello to Spanish"}]


@pytest.mark.asyncio
async def test_request_translation_multi_message() -> None:
    """Requirement 5: Multi-message chat request translation preserving roles."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_fake_chat_completion())

    adapter = OpenAIAdapter(client=mock_client)
    messages = [
        ChatMessage(role=MessageRole.USER, content="Step 1", name="alice"),
        ChatMessage(role=MessageRole.ASSISTANT, content="Step 2"),
        ChatMessage(role=MessageRole.USER, content="Step 3"),
    ]
    req = ProviderRequest(model="gpt-4o", messages=messages)

    await adapter.complete(req)

    kwargs = _get_await_kwargs(mock_client.chat.completions.create)
    assert kwargs["messages"] == [
        {"role": "user", "content": "Step 1", "name": "alice"},
        {"role": "assistant", "content": "Step 2"},
        {"role": "user", "content": "Step 3"},
    ]


@pytest.mark.asyncio
async def test_system_instruction_handling_standard_model() -> None:
    """Requirement 6: System instruction prepended with role='system' for standard models."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_fake_chat_completion())

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(
        model="gpt-4o",
        prompt="Hi",
        system_instruction="Be concise.",
    )

    await adapter.complete(req)

    kwargs = _get_await_kwargs(mock_client.chat.completions.create)
    assert kwargs["messages"][0] == {"role": "system", "content": "Be concise."}
    assert kwargs["messages"][1] == {"role": "user", "content": "Hi"}


@pytest.mark.asyncio
async def test_system_instruction_handling_reasoning_model() -> None:
    """Requirement 6: System instruction prepended with role='developer' for reasoning models."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_fake_chat_completion())

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(
        model="o1-mini",
        prompt="Solve math problem",
        system_instruction="Think step by step.",
    )

    await adapter.complete(req)

    kwargs = _get_await_kwargs(mock_client.chat.completions.create)
    assert kwargs["messages"][0] == {"role": "developer", "content": "Think step by step."}


@pytest.mark.asyncio
async def test_generation_parameters_mapping() -> None:
    """Requirement 7: Temperature, max_tokens, stop sequences, and extra parameters."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_fake_chat_completion())

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(
        model="gpt-4o",
        prompt="Code",
        temperature=0.4,
        max_tokens=512,
        stop_sequences=["```", "END"],
        extra_params={"top_p": 0.85, "seed": 100},
    )

    await adapter.complete(req)

    kwargs = _get_await_kwargs(mock_client.chat.completions.create)
    assert kwargs["temperature"] == 0.4
    assert kwargs["max_tokens"] == 512
    assert kwargs["stop"] == ["```", "END"]
    assert kwargs["top_p"] == 0.85
    assert kwargs["seed"] == 100


@pytest.mark.asyncio
async def test_reasoning_model_token_limit_uses_max_completion_tokens() -> None:
    """Requirement 7: Reasoning models (o1/o3) use max_completion_tokens instead of max_tokens."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_fake_chat_completion())

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(model="o1-preview", prompt="Logic", max_tokens=1024)

    await adapter.complete(req)

    kwargs = _get_await_kwargs(mock_client.chat.completions.create)
    assert "max_completion_tokens" in kwargs
    assert kwargs["max_completion_tokens"] == 1024
    assert "max_tokens" not in kwargs


@pytest.mark.asyncio
async def test_reasoning_model_temperature_customization_rejected() -> None:
    """Requirement 8: Temperature customization on reasoning models raises UnsupportedCapabilityError."""
    adapter = OpenAIAdapter(api_key="sk-test-key")
    req = ProviderRequest(model="o1-mini", prompt="Math", temperature=0.7)

    with pytest.raises(UnsupportedCapabilityError, match="does not support temperature customization"):
        await adapter.complete(req)


# ==============================================================================
# Targeted Hardening: Reserved / Adapter-Controlled Parameters Protection
# ==============================================================================


@pytest.mark.parametrize(
    "reserved_key,sample_val",
    [
        ("model", "gpt-4o-custom"),
        ("messages", [{"role": "user", "content": "override"}]),
        ("timeout", 5.0),
        ("stream", False),
        ("stream_options", {"include_usage": True}),
        ("temperature", 0.5),
        ("max_tokens", 256),
        ("max_completion_tokens", 256),
        ("stop", ["END"]),
        ("MODEL", "gpt-4o"),  # Case-insensitive protection
        ("TimeOut", 10.0),    # Case-insensitive protection
        ("STOP", ["\n"]),     # Case-insensitive protection
        ("Stream_Options", {}),
    ],
)
@pytest.mark.asyncio
async def test_reserved_parameters_rejected_in_extra_params(reserved_key: str, sample_val: Any) -> None:
    """T019 Hardening: Reserved adapter-controlled parameters in extra_params are rejected."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock()

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(
        model="gpt-4o",
        prompt="Test prompt",
        extra_params={reserved_key: sample_val},
    )

    with pytest.raises(ProviderInvalidRequestError) as exc_info:
        await adapter.complete(req)

    err = exc_info.value
    assert err.http_status == 400
    assert err.error_code == "PROVIDER_INVALID_REQUEST"
    assert "adapter-controlled" in err.message
    # Assert zero upstream calls made
    mock_client.chat.completions.create.assert_not_called()


@pytest.mark.parametrize("stream_key", ["stream", "STREAM", "Stream"])
@pytest.mark.asyncio
async def test_stream_true_in_extra_params_raises_unsupported_capability(stream_key: str) -> None:
    """T019 Hardening: Attempts to enable streaming via extra_params are rejected as unsupported."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock()

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(
        model="gpt-4o",
        prompt="Stream attempt",
        extra_params={stream_key: True},
    )

    with pytest.raises(UnsupportedCapabilityError) as exc_info:
        await adapter.complete(req)

    err = exc_info.value
    assert err.http_status == 400
    assert err.error_code == "UNSUPPORTED_CAPABILITY"
    assert "dedicated streaming method" in err.message
    assert err.context["rejected_param"] == stream_key
    # Zero upstream calls made
    mock_client.chat.completions.create.assert_not_called()


@pytest.mark.asyncio
async def test_legitimate_pass_through_options_reach_sdk_unchanged() -> None:
    """T019 Hardening: Legitimate extra_params pass through to OpenAI SDK create call."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_fake_chat_completion())

    adapter = OpenAIAdapter(client=mock_client)
    legitimate_extras = {
        "top_p": 0.88,
        "seed": 999,
        "response_format": {"type": "json_object"},
        "user": "app-user-42",
        "presence_penalty": 0.25,
        "frequency_penalty": 0.15,
        "n": 1,
    }
    req = ProviderRequest(
        model="gpt-4o",
        prompt="Generate JSON",
        extra_params=legitimate_extras,
    )

    await adapter.complete(req)

    mock_client.chat.completions.create.assert_awaited_once()
    kwargs = _get_await_kwargs(mock_client.chat.completions.create)
    for k, v in legitimate_extras.items():
        assert kwargs[k] == v


@pytest.mark.asyncio
async def test_normal_adapter_managed_values_continue_to_work() -> None:
    """T019 Hardening: Standard ProviderRequest fields properly configure the SDK payload."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_fake_chat_completion())

    adapter = OpenAIAdapter(client=mock_client, default_timeout=30.0)
    req = ProviderRequest(
        model="gpt-4o",
        prompt="Standard query",
        system_instruction="Be accurate",
        temperature=0.6,
        max_tokens=300,
        stop_sequences=["STOP", "HALT"],
        timeout=14.0,
        extra_params={"top_p": 0.9},
    )

    await adapter.complete(req)

    mock_client.chat.completions.create.assert_awaited_once()
    kwargs = _get_await_kwargs(mock_client.chat.completions.create)
    assert kwargs["model"] == "gpt-4o"
    assert kwargs["temperature"] == 0.6
    assert kwargs["max_tokens"] == 300
    assert kwargs["stop"] == ["STOP", "HALT"]
    assert kwargs["timeout"] == 14.0
    assert kwargs["top_p"] == 0.9
    assert kwargs["messages"][0] == {"role": "system", "content": "Be accurate"}
    assert kwargs["messages"][1] == {"role": "user", "content": "Standard query"}


def test_openai_reserved_params_set_contents() -> None:
    """Verify that OPENAI_RESERVED_PARAMS contains all required reserved keys."""
    required = {
        "model",
        "messages",
        "timeout",
        "stream",
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "stop",
    }
    assert required.issubset(OPENAI_RESERVED_PARAMS)


# ==============================================================================
# Response Normalization & Usage Tests
# ==============================================================================


@pytest.mark.asyncio
async def test_successful_response_normalization() -> None:
    """Requirement 9, 11 & 12: Content, finish reason, actual model, metadata, and latency."""
    fake_resp = _fake_chat_completion(
        content="Generated answer",
        model="gpt-4o-2024-08-06",
        finish_reason="stop",
        prompt_tokens=12,
        completion_tokens=6,
        total_tokens=18,
        response_id="chatcmpl-xyz",
        system_fingerprint="fp_custom",
    )

    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=fake_resp)

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(model="gpt-4o", prompt="Hello", request_id="req-corr-456")

    resp: ProviderResponse = await adapter.complete(req)

    assert resp.provider == "openai"
    assert resp.model == "gpt-4o-2024-08-06"  # Preserves actual returned model
    assert resp.content == "Generated answer"
    assert resp.finish_reason == "stop"
    assert resp.request_id == "req-corr-456"
    assert resp.latency_ms >= 0.0
    assert resp.metadata["id"] == "chatcmpl-xyz"
    assert resp.metadata["system_fingerprint"] == "fp_custom"

    assert resp.usage is not None
    assert resp.usage.input_tokens == 12
    assert resp.usage.output_tokens == 6
    assert resp.usage.total_tokens == 18


@pytest.mark.asyncio
async def test_response_with_missing_usage() -> None:
    """Requirement 10: Usage absence does not invent counts."""
    fake_resp = _fake_chat_completion(
        content="No usage content",
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
    )
    fake_resp.usage = None

    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=fake_resp)

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(model="gpt-4o", prompt="Hello")

    resp = await adapter.complete(req)
    assert resp.usage is None


# ==============================================================================
# Error Mapping & HTTP Semantics Tests
# ==============================================================================


@pytest.mark.parametrize(
    "upstream_exc,expected_cls,expected_status,expected_code",
    [
        (
            openai.AuthenticationError(
                "Incorrect API key provided: sk-secret-12345",
                response=_dummy_http_response(401),
                body={"error": {"message": "Invalid key"}},
            ),
            ProviderAuthenticationError,
            502,
            "PROVIDER_AUTHENTICATION_ERROR",
        ),
        (
            openai.PermissionDeniedError(
                "Access denied for project",
                response=_dummy_http_response(403),
                body={"error": {"message": "Access denied"}},
            ),
            ProviderAuthenticationError,
            502,
            "PROVIDER_AUTHENTICATION_ERROR",
        ),
        (
            openai.RateLimitError(
                "Rate limit reached for requests",
                response=_dummy_http_response(429),
                body={"error": {"message": "Rate limit"}},
            ),
            ProviderRateLimitError,
            429,
            "PROVIDER_RATE_LIMIT_EXCEEDED",
        ),
        (
            openai.APITimeoutError(request=MagicMock()),
            ProviderTimeoutError,
            504,
            "PROVIDER_TIMEOUT",
        ),
        (
            openai.APIConnectionError(request=MagicMock()),
            ProviderRequestError,
            502,
            "PROVIDER_REQUEST_FAILED",
        ),
        (
            openai.BadRequestError(
                "Invalid model name requested",
                response=_dummy_http_response(400),
                body={"error": {"message": "Bad request"}},
            ),
            ProviderInvalidRequestError,
            502,  # Upstream payload rejection mapped to 502 to avoid blaming caller
            "PROVIDER_INVALID_REQUEST",
        ),
        (
            openai.UnprocessableEntityError(
                "Unprocessable content",
                response=_dummy_http_response(422),
                body={"error": {"message": "Unprocessable"}},
            ),
            ProviderInvalidRequestError,
            502,
            "PROVIDER_INVALID_REQUEST",
        ),
        (
            openai.InternalServerError(
                "OpenAI server down for maintenance",
                response=_dummy_http_response(503),
                body={"error": {"message": "Unavailable"}},
            ),
            ProviderUnavailableError,
            503,
            "PROVIDER_UNAVAILABLE",
        ),
        (
            openai.InternalServerError(
                "Internal server error",
                response=_dummy_http_response(500),
                body={"error": {"message": "Server error"}},
            ),
            ProviderExecutionError,
            502,
            "PROVIDER_EXECUTION_ERROR",
        ),
        (
            openai.OpenAIError("Generic SDK failure"),
            ProviderRequestError,
            502,
            "PROVIDER_REQUEST_FAILED",
        ),
    ],
)
@pytest.mark.asyncio
async def test_upstream_error_mapping(
    upstream_exc: Exception,
    expected_cls: type[Exception],
    expected_status: int,
    expected_code: str,
) -> None:
    """Requirement 13-19: Upstream OpenAI exceptions mapped to unified exception hierarchy."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=upstream_exc)

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(model="gpt-4o", prompt="Test")

    with pytest.raises(expected_cls) as exc_info:
        await adapter.complete(req)

    err = exc_info.value
    assert isinstance(err, expected_cls)
    assert getattr(err, "http_status") == expected_status
    assert getattr(err, "error_code") == expected_code


@pytest.mark.asyncio
async def test_error_sanitizes_credentials_and_secrets() -> None:
    """Requirement 20: Sensitive API keys in exception messages are redacted."""
    sensitive_error = openai.AuthenticationError(
        "Invalid key sk-proj-supersecretkey999 supplied to https://api.openai.com/v1",
        response=_dummy_http_response(401),
        body={"error": {"message": "Bad key"}},
    )

    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=sensitive_error)

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(model="gpt-4o", prompt="Test")

    with pytest.raises(ProviderAuthenticationError) as exc_info:
        await adapter.complete(req)

    err = exc_info.value
    assert "sk-proj-supersecretkey999" not in str(err)
    assert "[REDACTED]" in str(err)
    # Public client_detail remains safe
    assert "sk-proj" not in err.client_detail


# ==============================================================================
# Lifecycle, Timeout, and Cancellation Tests
# ==============================================================================


@pytest.mark.asyncio
async def test_async_context_manager_and_aclose() -> None:
    """Requirement 21: Async context manager invokes aclose on exit."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.close = AsyncMock()

    adapter = OpenAIAdapter(client=mock_client)
    async with adapter:
        pass

    mock_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_request_timeout_override() -> None:
    """Requirement 22: Request-level timeout override is respected."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_fake_chat_completion())

    adapter = OpenAIAdapter(client=mock_client, default_timeout=30.0)
    req = ProviderRequest(model="gpt-4o", prompt="Fast", timeout=5.5)

    await adapter.complete(req)

    kwargs = _get_await_kwargs(mock_client.chat.completions.create)
    assert kwargs["timeout"] == 5.5


@pytest.mark.asyncio
async def test_cooperative_cancellation_preserved() -> None:
    """Requirement 23: asyncio.CancelledError is never swallowed."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=asyncio.CancelledError("Task cancelled"))

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(model="gpt-4o", prompt="Cancel test")

    with pytest.raises(asyncio.CancelledError):
        await adapter.complete(req)


@pytest.mark.asyncio
async def test_single_call_no_hidden_retries() -> None:
    """Requirement 25: Adapter executes exactly one upstream call with max_retries=0."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_fake_chat_completion())

    adapter = OpenAIAdapter(client=mock_client)
    req = ProviderRequest(model="gpt-4o", prompt="No retry")

    await adapter.complete(req)

    assert mock_client.chat.completions.create.await_count == 1


# ==============================================================================
# Health Check Tests
# ==============================================================================


@pytest.mark.asyncio
async def test_check_health_unconfigured_key_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify health check returns False when API key is missing."""
    monkeypatch.setattr("llm_cost_router.settings.OPENAI_API_KEY", None)
    adapter = OpenAIAdapter(api_key=None)
    health = await adapter.check_health()
    assert health is False


@pytest.mark.asyncio
async def test_check_health_success() -> None:
    """Verify health check returns True when models.list succeeds."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.models = MagicMock()
    mock_client.models.list = AsyncMock(return_value=[])

    adapter = OpenAIAdapter(api_key="sk-test", client=mock_client)
    health = await adapter.check_health()
    assert health is True


@pytest.mark.asyncio
async def test_check_health_failure() -> None:
    """Verify health check returns False when models.list fails."""
    mock_client = MagicMock(spec=AsyncOpenAI)
    mock_client.models = MagicMock()
    mock_client.models.list = AsyncMock(side_effect=openai.APIConnectionError(request=MagicMock()))

    adapter = OpenAIAdapter(api_key="sk-test", client=mock_client)
    health = await adapter.check_health()
    assert health is False


# ==============================================================================
# Optional Live Service Connection Probe
# ==============================================================================


@pytest.mark.live_service
@pytest.mark.asyncio
async def test_openai_live_connection_probe() -> None:
    """Optional live probe that only executes when a real OPENAI_API_KEY is configured."""
    api_key = get_settings().get_secret_value("openai_api_key")
    if not api_key:
        pytest.skip("OPENAI_API_KEY is not configured in the environment; skipping live probe.")

    adapter = OpenAIAdapter(api_key=api_key, default_timeout=15.0)
    req = ProviderRequest(
        model="gpt-4o-mini",
        prompt="Reply with the single word PONG",
        max_tokens=5,
    )
    async with adapter:
        resp = await adapter.complete(req)
        assert resp.provider == "openai"
        assert len(resp.content.strip()) > 0
        assert resp.usage is not None
        assert resp.usage.input_tokens is not None
