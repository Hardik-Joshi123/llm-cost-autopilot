"""Focused unit and contract tests for the AnthropicAdapter.

Covers all 25 specific test requirements from T020:
1. BaseProvider contract and async execution.
2. Constructor and settings-based credentials.
3. Missing credentials.
4. No import-time network calls.
5. SDK retry disabling (max_retries=0).
6. Prompt-only request translation.
7. Multi-turn conversation role and ordering preservation.
8. Top-level system instruction handling.
9. Unsupported system/message role cases.
10. Required max-token default or validation behavior.
11. Temperature, stop sequences, timeout, and supported pass-through parameters.
12. Reserved-parameter rejection, including casing variants.
13. Streaming attempts rejected before SDK invocation.
14. Zero SDK calls for invalid requests.
15. Successful multi-block text response normalization.
16. Actual returned model and response ID.
17. Correct handling of tool-use/non-text blocks.
18. Missing, partial, and extended token usage, including cache-related fields.
19. All mapped upstream exception categories.
20. Safe error messages and credential redaction.
21. Async client closure and context manager behavior.
22. Cancellation propagation.
23. Exactly one SDK attempt per adapter completion call.
24. Safe health-check behavior.
25. Legacy Anthropic compatibility.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic
from anthropic import AsyncAnthropic
from anthropic.types import Message, TextBlock, ToolUseBlock, Usage
import httpx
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
from llm_cost_router.models.registry import get_model
from llm_cost_router.providers.anthropic_adapter import (
    ANTHROPIC_RESERVED_PARAMS,
    DEFAULT_ANTHROPIC_MAX_TOKENS,
    AnthropicAdapter,
)
from llm_cost_router.providers.anthropic_provider import AnthropicProvider
from llm_cost_router.providers.interface import (
    ChatMessage,
    MessageRole,
    ProviderCapability,
    ProviderRequest,
    ProviderResponse,
)
from llm_cost_router.settings import get_settings

pytestmark = [pytest.mark.unit, pytest.mark.providers]


# ==============================================================================
# Helper Factories
# ==============================================================================


def _dummy_http_response(status_code: int = 400) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
    )


def _get_await_kwargs(mock_async_func: Any) -> dict[str, Any]:
    call_args = mock_async_func.await_args
    assert call_args is not None
    return call_args.kwargs  # type: ignore[no-any-return]


def _make_mock_message(
    *,
    text: str = "Claude response text",
    model: str = "claude-3-5-sonnet-20241022",
    msg_id: str = "msg_test_123",
    role: str = "assistant",
    stop_reason: str = "end_turn",
    input_tokens: int = 25,
    output_tokens: int = 50,
    extra_content: list[Any] | None = None,
    usage: Usage | None = None,
) -> Message:
    content: list[Any] = [TextBlock(text=text, type="text")]
    if extra_content:
        content.extend(extra_content)

    if usage is None:
        usage = Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    return Message(
        id=msg_id,
        content=content,
        model=model,
        role=role,  # type: ignore[arg-type]
        stop_reason=stop_reason,  # type: ignore[arg-type]
        type="message",
        usage=usage,
    )


# ==============================================================================
# 1. Adapter Initialization, Credentials, Retries & Contract
# ==============================================================================


def test_anthropic_adapter_initialization_with_explicit_key() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-explicit-test-key", default_timeout=45.0)
    assert adapter.provider_name == "anthropic"
    assert adapter.default_timeout == 45.0
    assert adapter._api_key == "sk-ant-explicit-test-key"


def test_anthropic_adapter_initialization_from_settings() -> None:
    with patch("llm_cost_router.providers.anthropic_adapter.settings.ANTHROPIC_API_KEY", "sk-ant-settings-key"):
        adapter = AnthropicAdapter()
        assert adapter._api_key == "sk-ant-settings-key"


def test_anthropic_adapter_missing_credentials_raises_auth_error() -> None:
    adapter = AnthropicAdapter(api_key=None)
    adapter._api_key = None

    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="Hello")
    with pytest.raises(ProviderAuthenticationError) as exc_info:
        asyncio.run(adapter.complete(req))

    assert "Anthropic API key is missing" in str(exc_info.value)
    assert exc_info.value.http_status == 502


def test_anthropic_adapter_whitespace_credentials_raises_auth_error() -> None:
    adapter = AnthropicAdapter(api_key="   \t\n  ")
    assert adapter._api_key is None

    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="Hello")
    with pytest.raises(ProviderAuthenticationError) as exc_info:
        asyncio.run(adapter.complete(req))

    assert "Anthropic API key is missing" in str(exc_info.value)


def test_anthropic_adapter_no_network_on_import_or_init() -> None:
    with patch("anthropic.AsyncAnthropic") as mock_cls:
        adapter = AnthropicAdapter(api_key="sk-ant-test")
        mock_cls.assert_not_called()
        assert adapter._client is None


def test_anthropic_adapter_disables_sdk_retries() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test-key")
    client = adapter._get_client()
    assert isinstance(client, AsyncAnthropic)
    assert client.max_retries == 0


def test_anthropic_adapter_capabilities_declaration() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test")
    caps = adapter.get_capabilities()
    assert ProviderCapability.CHAT in caps
    assert ProviderCapability.COMPLETION in caps
    assert ProviderCapability.SYSTEM_INSTRUCTION in caps
    assert ProviderCapability.MAX_TOKENS in caps
    assert ProviderCapability.STOP_SEQUENCES in caps
    assert ProviderCapability.TOOLS in caps

    # Omitted capabilities:
    # - TEMPERATURE: current Anthropic Messages API removed temperature; T028 owns model capability registry
    # - VISION: T018 ProviderRequest/ChatMessage schema is text-only
    # - JSON_MODE: OpenAI-specific
    assert ProviderCapability.TEMPERATURE not in caps
    assert ProviderCapability.VISION not in caps
    assert ProviderCapability.STREAMING in caps
    assert ProviderCapability.JSON_MODE not in caps
    assert adapter.supports_capability(ProviderCapability.TEMPERATURE) is False
    assert adapter.supports_capability(ProviderCapability.VISION) is False


def test_vision_capability_not_advertised_because_schema_is_text_only() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test")
    assert adapter.supports_capability(ProviderCapability.VISION) is False
    assert ProviderCapability.VISION not in adapter.get_capabilities()


# ==============================================================================
# 2. Request Translation & Generation Parameters
# ==============================================================================


def test_request_translation_prompt_only() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test")
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="Explain quantum computing briefly.")
    kwargs = adapter._translate_request(req)

    assert kwargs["model"] == "claude-3-5-sonnet-20241022"
    assert kwargs["max_tokens"] == DEFAULT_ANTHROPIC_MAX_TOKENS
    assert kwargs["messages"] == [{"role": "user", "content": "Explain quantum computing briefly."}]
    assert "system" not in kwargs


def test_request_translation_multi_turn_conversation_roles_and_order() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test")
    req = ProviderRequest(
        model="claude-3-5-sonnet-20241022",
        messages=[
            ChatMessage(role=MessageRole.USER, content="Hello Claude"),
            ChatMessage(role=MessageRole.ASSISTANT, content="Hello! How can I help?"),
            ChatMessage(role=MessageRole.USER, content="Write a python function."),
        ],
    )
    kwargs = adapter._translate_request(req)

    assert len(kwargs["messages"]) == 3
    assert kwargs["messages"][0] == {"role": "user", "content": "Hello Claude"}
    assert kwargs["messages"][1] == {"role": "assistant", "content": "Hello! How can I help?"}
    assert kwargs["messages"][2] == {"role": "user", "content": "Write a python function."}


def test_request_translation_top_level_system_instruction() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test")
    req = ProviderRequest(
        model="claude-3-5-sonnet-20241022",
        prompt="Write a test",
        system_instruction="You are a strict test engineer.",
    )
    kwargs = adapter._translate_request(req)

    assert kwargs["system"] == "You are a strict test engineer."
    assert kwargs["messages"] == [{"role": "user", "content": "Write a test"}]


def test_request_translation_system_messages_in_messages_array_extracted_to_top_level_system() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test")
    req = ProviderRequest(
        model="claude-3-5-sonnet-20241022",
        messages=[
            ChatMessage(role=MessageRole.SYSTEM, content="System prompt from chat history."),
            ChatMessage(role=MessageRole.USER, content="User inquiry."),
        ],
    )
    kwargs = adapter._translate_request(req)

    # In Anthropic API, system role cannot be in messages array; must be top-level system parameter
    assert kwargs["system"] == "System prompt from chat history."
    assert kwargs["messages"] == [{"role": "user", "content": "User inquiry."}]


def test_request_translation_combined_system_instruction_and_system_messages() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test")
    req = ProviderRequest(
        model="claude-3-5-sonnet-20241022",
        system_instruction="Base system instruction.",
        messages=[
            ChatMessage(role=MessageRole.SYSTEM, content="Supplemental system instruction."),
            ChatMessage(role=MessageRole.USER, content="Execute task."),
        ],
    )
    kwargs = adapter._translate_request(req)

    assert kwargs["system"] == "Base system instruction.\n\nSupplemental system instruction."
    assert kwargs["messages"] == [{"role": "user", "content": "Execute task."}]


def test_request_translation_empty_messages_after_system_filter_raises_error() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test")
    req = ProviderRequest(
        model="claude-3-5-sonnet-20241022",
        messages=[
            ChatMessage(role=MessageRole.SYSTEM, content="Only a system instruction provided."),
        ],
    )
    with pytest.raises(ProviderInvalidRequestError) as exc_info:
        adapter._translate_request(req)

    assert "Anthropic requires at least one user or assistant message" in str(exc_info.value)
    assert exc_info.value.http_status == 400


def test_request_translation_default_max_tokens() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test", default_max_tokens=2048)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="hi")
    kwargs = adapter._translate_request(req)
    assert kwargs["max_tokens"] == 2048


def test_request_translation_custom_max_tokens() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test")
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="hi", max_tokens=512)
    kwargs = adapter._translate_request(req)
    assert kwargs["max_tokens"] == 512


@pytest.mark.parametrize("temp_val", [0.0, 0.5, 0.7, 1.0])
def test_temperature_request_rejected_as_unsupported_capability(temp_val: float) -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="hi", temperature=temp_val)

    with pytest.raises(UnsupportedCapabilityError) as exc_info:
        adapter._translate_request(req)

    assert "does not support temperature" in str(exc_info.value)
    assert exc_info.value.http_status == 400

    # Also verify through complete() to guarantee zero upstream SDK calls
    with pytest.raises(UnsupportedCapabilityError):
        asyncio.run(adapter.complete(req))

    mock_client.messages.create.assert_not_called()


def test_temperature_in_extra_params_rejected_as_reserved() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(
        model="claude-3-5-sonnet-20241022",
        prompt="hi",
        extra_params={"temperature": 0.7},
    )

    with pytest.raises(ProviderInvalidRequestError) as exc_info:
        asyncio.run(adapter.complete(req))

    assert "reserved and adapter-controlled" in str(exc_info.value)
    assert exc_info.value.http_status == 400
    mock_client.messages.create.assert_not_called()


def test_request_translation_stop_sequences() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test")
    req = ProviderRequest(
        model="claude-3-5-sonnet-20241022",
        prompt="hi",
        stop_sequences=["STOP", "\n\nHuman:"],
    )
    kwargs = adapter._translate_request(req)
    assert kwargs["stop_sequences"] == ["STOP", "\n\nHuman:"]


def test_request_translation_pass_through_direct_kwargs() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test")
    tools_def = [{"name": "search", "description": "Search web", "input_schema": {"type": "object"}}]
    meta_def = {"user_id": "usr_999"}
    req = ProviderRequest(
        model="claude-3-5-sonnet-20241022",
        prompt="hi",
        extra_params={"tools": tools_def, "metadata": meta_def},
    )
    kwargs = adapter._translate_request(req)
    assert kwargs["tools"] == tools_def
    assert kwargs["metadata"] == meta_def


def test_request_translation_pass_through_body_kwargs() -> None:
    adapter = AnthropicAdapter(api_key="sk-ant-test")
    req = ProviderRequest(
        model="claude-3-5-sonnet-20241022",
        prompt="hi",
        extra_params={"top_p": 0.95, "top_k": 40},
    )
    kwargs = adapter._translate_request(req)
    assert kwargs["extra_body"]["top_p"] == 0.95
    assert kwargs["extra_body"]["top_k"] == 40


# ==============================================================================
# 3. Reserved Parameters & Streaming Guards
# ==============================================================================


@pytest.mark.parametrize(
    "reserved_key",
    [
        "model",
        "MODEL",
        "messages",
        "MESSAGES",
        "system",
        "SYSTEM",
        "system_instruction",
        "max_tokens",
        "Max_Tokens",
        "temperature",
        "stop_sequences",
        "STOP_SEQUENCES",
        "timeout",
        "TimeOut",
        "stream",
        "api_key",
        "auth_token",
        "base_url",
        "default_headers",
        "max_retries",
        "http_client",
    ],
)
def test_reserved_parameters_rejected_in_extra_params(reserved_key: str) -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)

    # When stream is False, it should be rejected as a reserved parameter
    val: Any = False if reserved_key.lower() == "stream" else "caller-override"
    req = ProviderRequest(
        model="claude-3-5-sonnet-20241022",
        prompt="test prompt",
        extra_params={reserved_key: val},
    )

    with pytest.raises(ProviderInvalidRequestError) as exc_info:
        asyncio.run(adapter.complete(req))

    assert exc_info.value.http_status == 400
    assert "reserved and adapter-controlled" in str(exc_info.value)
    # Zero upstream calls made
    mock_client.messages.create.assert_not_called()


@pytest.mark.parametrize("stream_key", ["stream", "STREAM", "Stream"])
def test_stream_true_in_extra_params_raises_unsupported_capability(stream_key: str) -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)

    req = ProviderRequest(
        model="claude-3-5-sonnet-20241022",
        prompt="test prompt",
        extra_params={stream_key: True},
    )

    with pytest.raises(UnsupportedCapabilityError) as exc_info:
        asyncio.run(adapter.complete(req))

    assert exc_info.value.http_status == 400
    assert "dedicated streaming method" in str(exc_info.value)
    mock_client.messages.create.assert_not_called()


def test_anthropic_reserved_params_set_contents() -> None:
    required = {
        "model",
        "messages",
        "system",
        "system_instruction",
        "max_tokens",
        "temperature",
        "stop_sequences",
        "timeout",
        "stream",
        "api_key",
        "auth_token",
        "base_url",
        "default_headers",
        "max_retries",
        "http_client",
    }
    assert required.issubset(ANTHROPIC_RESERVED_PARAMS)


# ==============================================================================
# 4. Successful Response Normalization & Tool-Use Handling
# ==============================================================================


@pytest.mark.asyncio
async def test_successful_response_normalization() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    mock_msg = _make_mock_message(
        text="Hello from Claude!",
        model="claude-3-5-sonnet-20241022",
        msg_id="msg_01XYZ",
        stop_reason="end_turn",
        input_tokens=12,
        output_tokens=34,
    )
    mock_client.messages.create = AsyncMock(return_value=mock_msg)

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="hi", request_id="req-corr-456")

    resp = await adapter.complete(req)

    assert isinstance(resp, ProviderResponse)
    assert resp.provider == "anthropic"
    assert resp.model == "claude-3-5-sonnet-20241022"
    assert resp.content == "Hello from Claude!"
    assert resp.finish_reason == "end_turn"
    assert resp.request_id == "req-corr-456"
    assert resp.latency_ms >= 0.0
    assert resp.metadata["id"] == "msg_01XYZ"
    assert resp.metadata["role"] == "assistant"
    assert resp.raw_response is mock_msg

    assert resp.usage is not None
    assert resp.usage.input_tokens == 12
    assert resp.usage.output_tokens == 34
    assert resp.usage.total_tokens is None
    assert resp.usage.total_source == "unknown"


@pytest.mark.asyncio
async def test_multi_block_text_response_concatenation() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    mock_msg = Message(
        id="msg_multi_1",
        content=[
            TextBlock(text="Block 1. ", type="text"),
            TextBlock(text="Block 2. ", type="text"),
            TextBlock(text="Block 3.", type="text"),
        ],
        model="claude-3-5-sonnet-20241022",
        role="assistant",
        stop_reason="end_turn",
        type="message",
        usage=Usage(input_tokens=10, output_tokens=15),
    )
    mock_client.messages.create = AsyncMock(return_value=mock_msg)

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="multi block")

    resp = await adapter.complete(req)
    assert resp.content == "Block 1. Block 2. Block 3."


@pytest.mark.asyncio
async def test_actual_returned_model_identity_preserved() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    mock_msg = _make_mock_message(
        model="claude-3-5-sonnet-20241022-v1:0",  # Actual upstream provider model
    )
    mock_client.messages.create = AsyncMock(return_value=mock_msg)

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-latest", prompt="test")

    resp = await adapter.complete(req)
    assert resp.model == "claude-3-5-sonnet-20241022-v1:0"


@pytest.mark.asyncio
async def test_response_with_tool_use_blocks() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    tool_block = ToolUseBlock(
        id="toolu_01A",
        input={"location": "San Francisco, CA"},
        name="get_weather",
        type="tool_use",
    )
    mock_msg = Message(
        id="msg_tool_1",
        content=[tool_block],
        model="claude-3-5-sonnet-20241022",
        role="assistant",
        stop_reason="tool_use",
        type="message",
        usage=Usage(input_tokens=20, output_tokens=30),
    )
    mock_client.messages.create = AsyncMock(return_value=mock_msg)

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="What is the weather?")

    resp = await adapter.complete(req)
    assert resp.content == ""
    assert resp.finish_reason == "tool_use"
    assert "tool_calls" in resp.metadata
    assert len(resp.metadata["tool_calls"]) == 1
    assert resp.metadata["tool_calls"][0] == {
        "id": "toolu_01A",
        "name": "get_weather",
    }
    assert resp.metadata["tool_use"] == resp.metadata["tool_calls"]
    assert resp.metadata["outcome"] == "non_text"
    assert "San Francisco, CA" not in resp.model_dump_json()


@pytest.mark.asyncio
async def test_response_with_mixed_text_and_tool_use_blocks() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    text_block = TextBlock(text="I will check the weather for you.", type="text")
    tool_block = ToolUseBlock(
        id="toolu_02B",
        input={"query": "weather NYC"},
        name="weather_tool",
        type="tool_use",
    )
    mock_msg = Message(
        id="msg_mixed",
        content=[text_block, tool_block],
        model="claude-3-5-sonnet-20241022",
        role="assistant",
        stop_reason="tool_use",
        type="message",
        usage=Usage(input_tokens=25, output_tokens=35),
    )
    mock_client.messages.create = AsyncMock(return_value=mock_msg)

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="Check weather NYC")

    resp = await adapter.complete(req)
    assert resp.content == "I will check the weather for you."
    assert resp.finish_reason == "tool_use"
    assert resp.metadata["tool_calls"][0]["name"] == "weather_tool"


# ==============================================================================
# 5. Token Usage Accounting
# ==============================================================================


@pytest.mark.asyncio
async def test_token_usage_cache_fields_preserved() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    usage = Usage(
        input_tokens=100,
        output_tokens=50,
        cache_creation_input_tokens=20,
        cache_read_input_tokens=80,
    )
    mock_msg = _make_mock_message(usage=usage)
    mock_client.messages.create = AsyncMock(return_value=mock_msg)

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="cached prompt")

    resp = await adapter.complete(req)
    assert resp.usage is not None
    assert resp.usage.input_tokens == 100
    assert resp.usage.output_tokens == 50
    assert resp.usage.input_tokens_total == 200
    assert resp.usage.total_tokens == 250
    assert resp.usage.total_source == "derived"
    assert resp.usage.raw_usage.get("cache_creation_input_tokens") == 20
    assert resp.usage.raw_usage.get("cache_read_input_tokens") == 80


@pytest.mark.asyncio
async def test_token_usage_missing_or_none() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    mock_msg = Message.model_construct(
        id="msg_no_usage",
        content=[TextBlock(text="No usage text", type="text")],
        model="claude-3-5-sonnet-20241022",
        role="assistant",
        stop_reason="end_turn",
        type="message",
        usage=None,
    )
    mock_client.messages.create = AsyncMock(return_value=mock_msg)

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="hi")

    resp = await adapter.complete(req)
    assert resp.usage is None


@pytest.mark.asyncio
async def test_token_usage_partial_without_inventing_counts() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    usage = Usage.model_construct(
        input_tokens=42,
        output_tokens=None,
    )
    mock_msg = _make_mock_message(usage=usage)
    mock_client.messages.create = AsyncMock(return_value=mock_msg)

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="hi")

    resp = await adapter.complete(req)
    assert resp.usage is not None
    assert resp.usage.input_tokens == 42
    assert resp.usage.output_tokens is None
    assert resp.usage.total_tokens is None  # Does not guess missing output count


# ==============================================================================
# 6. Comprehensive Error Mapping & HTTP Semantics
# ==============================================================================


@pytest.mark.parametrize(
    ("upstream_exc", "expected_err_cls", "expected_status", "expected_code"),
    [
        (
            anthropic.AuthenticationError(
                "Invalid API key",
                response=_dummy_http_response(401),
                body=None,
            ),
            ProviderAuthenticationError,
            502,
            "PROVIDER_AUTHENTICATION_ERROR",
        ),
        (
            anthropic.PermissionDeniedError(
                "Permission denied",
                response=_dummy_http_response(403),
                body=None,
            ),
            ProviderAuthenticationError,
            502,
            "PROVIDER_AUTHENTICATION_ERROR",
        ),
        (
            anthropic.RateLimitError(
                "Rate limit exceeded",
                response=_dummy_http_response(429),
                body=None,
            ),
            ProviderRateLimitError,
            429,
            "PROVIDER_RATE_LIMIT_EXCEEDED",
        ),
        (
            anthropic.APITimeoutError(
                request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            ),
            ProviderTimeoutError,
            504,
            "PROVIDER_TIMEOUT",
        ),
        (
            anthropic.APIConnectionError(
                request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            ),
            ProviderRequestError,
            502,
            "PROVIDER_REQUEST_FAILED",
        ),
        (
            anthropic.BadRequestError(
                "Upstream rejected payload format",
                response=_dummy_http_response(400),
                body=None,
            ),
            ProviderInvalidRequestError,
            502,  # Upstream 400 Bad Request maps to 502 to avoid blaming caller!
            "PROVIDER_INVALID_REQUEST",
        ),
        (
            anthropic.UnprocessableEntityError(
                "Unprocessable entity",
                response=_dummy_http_response(422),
                body=None,
            ),
            ProviderInvalidRequestError,
            502,
            "PROVIDER_INVALID_REQUEST",
        ),
        (
            anthropic.NotFoundError(
                "Model not found",
                response=_dummy_http_response(404),
                body=None,
            ),
            ProviderRequestError,
            502,
            "PROVIDER_REQUEST_FAILED",
        ),
        (
            anthropic.OverloadedError(
                "Anthropic is temporarily overloaded",
                response=_dummy_http_response(529),
                body=None,
            ),
            ProviderUnavailableError,
            503,
            "PROVIDER_UNAVAILABLE",
        ),
        (
            anthropic.ServiceUnavailableError(
                "Service unavailable",
                response=_dummy_http_response(503),
                body=None,
            ),
            ProviderUnavailableError,
            503,
            "PROVIDER_UNAVAILABLE",
        ),
        (
            anthropic.InternalServerError(
                "Internal server error",
                response=_dummy_http_response(500),
                body=None,
            ),
            ProviderExecutionError,
            502,
            "PROVIDER_EXECUTION_ERROR",
        ),
        (
            anthropic.AnthropicError("Generic SDK error"),
            ProviderRequestError,
            502,
            "PROVIDER_REQUEST_FAILED",
        ),
    ],
)
@pytest.mark.asyncio
async def test_upstream_error_mapping(
    upstream_exc: Exception,
    expected_err_cls: type[Exception],
    expected_status: int,
    expected_code: str,
) -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    mock_client.messages.create = AsyncMock(side_effect=upstream_exc)

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="hi")

    with pytest.raises(expected_err_cls) as exc_info:
        await adapter.complete(req)

    actual_err = exc_info.value
    assert actual_err.http_status == expected_status  # type: ignore[attr-defined]
    assert actual_err.error_code == expected_code  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_error_sanitizes_credentials_and_secrets() -> None:
    sensitive_token = "sk-ant-api03-verysecretkey1234567890abcdef"
    upstream_exc = anthropic.AuthenticationError(
        f"Unauthorized with {sensitive_token}",
        response=_dummy_http_response(401),
        body=None,
    )

    mock_client = AsyncMock(spec=AsyncAnthropic)
    mock_client.messages.create = AsyncMock(side_effect=upstream_exc)

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="hi")

    with pytest.raises(ProviderAuthenticationError) as exc_info:
        await adapter.complete(req)

    assert sensitive_token not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


# ==============================================================================
# 7. Lifecycle, Cancellation & Single Attempt
# ==============================================================================


@pytest.mark.asyncio
async def test_async_context_manager_and_aclose() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)

    async with adapter:
        assert adapter._client is not None

    mock_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_request_timeout_override() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    mock_client.messages.create = AsyncMock(return_value=_make_mock_message())

    adapter = AnthropicAdapter(api_key="sk-ant-test", default_timeout=30.0, client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="hi", timeout=12.5)

    await adapter.complete(req)
    call_kwargs = _get_await_kwargs(mock_client.messages.create)
    assert call_kwargs["timeout"] == 12.5


@pytest.mark.asyncio
async def test_cooperative_cancellation_preserved() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    mock_client.messages.create = AsyncMock(side_effect=asyncio.CancelledError())

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="hi")

    with pytest.raises(asyncio.CancelledError):
        await adapter.complete(req)


@pytest.mark.asyncio
async def test_single_call_no_hidden_retries() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    mock_client.messages.create = AsyncMock(return_value=_make_mock_message())

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    req = ProviderRequest(model="claude-3-5-sonnet-20241022", prompt="hi")

    await adapter.complete(req)
    assert mock_client.messages.create.await_count == 1


# ==============================================================================
# 8. Health Check
# ==============================================================================


@pytest.mark.asyncio
async def test_check_health_success() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    mock_client.models = AsyncMock()
    mock_client.models.list = AsyncMock(return_value=[])

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    is_healthy = await adapter.check_health()
    assert is_healthy is True
    mock_client.models.list.assert_awaited_once_with(limit=1)


@pytest.mark.asyncio
async def test_check_health_missing_api_key() -> None:
    adapter = AnthropicAdapter(api_key=None)
    adapter._api_key = None
    is_healthy = await adapter.check_health()
    assert is_healthy is False


@pytest.mark.asyncio
async def test_check_health_upstream_failure() -> None:
    mock_client = AsyncMock(spec=AsyncAnthropic)
    mock_client.models = AsyncMock()
    mock_client.models.list = AsyncMock(
        side_effect=anthropic.APIConnectionError(
            request=httpx.Request("GET", "https://api.anthropic.com/v1/models")
        )
    )

    adapter = AnthropicAdapter(api_key="sk-ant-test", client=mock_client)
    is_healthy = await adapter.check_health()
    assert is_healthy is False


# ==============================================================================
# 9. Backward Compatibility
# ==============================================================================


def test_legacy_anthropic_provider_backward_compatibility() -> None:
    # Ensure legacy synchronous provider remains fully functional
    provider = AnthropicProvider(api_key="fake-key")
    provider._client.messages.create = MagicMock(
        return_value=SimpleNamespace(
            usage=SimpleNamespace(input_tokens=8, output_tokens=4),
            content=[SimpleNamespace(type="text", text="hi there")],
            stop_reason="end_turn",
        )
    )

    response = provider.send("hi", get_model("claude-haiku-4-5"))
    assert response.output_text == "hi there"
    assert response.input_tokens == 8
    assert response.output_tokens == 4
    assert response.raw_finish_reason == "end_turn"


def test_module_exports() -> None:
    from llm_cost_router.providers import AnthropicAdapter as ExportedAdapter
    from llm_cost_router.providers.anthropic_provider import AnthropicAdapter as ReExportedAdapter
    from llm_cost_router.providers.base import AnthropicAdapter as BaseExportedAdapter

    assert ExportedAdapter is AnthropicAdapter
    assert ReExportedAdapter is AnthropicAdapter
    assert BaseExportedAdapter is AnthropicAdapter


# ==============================================================================
# 10. Live Connection Probe (Opt-in via ANTHROPIC_API_KEY environment variable)
# ==============================================================================


@pytest.mark.live_service
@pytest.mark.asyncio
async def test_anthropic_live_connection_probe() -> None:
    settings = get_settings()
    api_key = settings.get_secret_value("anthropic_api_key")
    if not api_key or api_key.startswith("missing-"):
        pytest.skip("ANTHROPIC_API_KEY not configured in environment; skipping live probe.")

    adapter = AnthropicAdapter()
    req = ProviderRequest(
        model="claude-3-5-haiku-20241022",
        prompt="Reply with 'PONG' only.",
        max_tokens=10,
    )
    resp = await adapter.complete(req)
    assert resp.provider == "anthropic"
    assert "PONG" in resp.content.upper()
    await adapter.aclose()
