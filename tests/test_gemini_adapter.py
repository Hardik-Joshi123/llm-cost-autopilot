"""Offline tests for the Gemini adapter and its SDK transport boundary."""

import asyncio
import gc
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from google import genai
from google.genai import errors, types

from llm_cost_router import settings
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
from llm_cost_router.providers import GeminiAdapter
from llm_cost_router.providers.base import GeminiAdapter as BaseExport
from llm_cost_router.providers.gemini_provider import GeminiAdapter as LegacyExport, GeminiProvider
from llm_cost_router.providers.interface import (
    BaseProvider,
    ChatMessage,
    ProviderCapability,
    ProviderRequest,
)

pytestmark = [pytest.mark.unit, pytest.mark.providers]


def response(text="answer", finish="STOP", usage=None):
    return types.GenerateContentResponse(
        model_version="actual-model",
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=text)]), finish_reason=finish)],
        usage_metadata=usage,
    )


@pytest.fixture
def fake_client():
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(return_value=response())
    client.aio.aclose = AsyncMock()
    return client


@pytest.fixture
def provider_request():
    return ProviderRequest(model="gemini-test", prompt="hello", request_id="req-1")


def test_public_exports_and_capabilities():
    assert GeminiAdapter is BaseExport is LegacyExport
    assert issubclass(GeminiAdapter, BaseProvider)
    assert GeminiProvider is not GeminiAdapter
    caps = GeminiAdapter(api_key="key").get_capabilities()
    assert ProviderCapability.CHAT in caps
    assert ProviderCapability.STREAMING in caps
    assert not caps.intersection({ProviderCapability.VISION, ProviderCapability.TOOLS})


@pytest.mark.asyncio
async def test_lazy_credentials_and_local_health(monkeypatch, provider_request):
    factory = MagicMock()
    monkeypatch.setattr("llm_cost_router.providers.gemini_adapter.genai.Client", factory)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "from-settings")
    adapter = GeminiAdapter()
    assert await adapter.check_health()
    assert not factory.called
    await adapter.aclose()
    await adapter.aclose()
    assert not factory.called
    assert not await adapter.check_health()
    with pytest.raises(ProviderExecutionError):
        await adapter.complete(provider_request)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["", "   "])
async def test_blank_explicit_key_does_not_fall_back_to_settings(monkeypatch, provider_request, key):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "from-settings")
    adapter = GeminiAdapter(api_key=key)
    assert not await adapter.check_health()
    with pytest.raises(ProviderAuthenticationError):
        await adapter.complete(provider_request)


@pytest.mark.asyncio
async def test_missing_key_is_authentication_error(monkeypatch, provider_request):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    adapter = GeminiAdapter()
    assert not await adapter.check_health()
    with pytest.raises(ProviderAuthenticationError):
        await adapter.complete(provider_request)


@pytest.mark.asyncio
async def test_client_initialization_error_does_not_expose_upstream_text(monkeypatch, provider_request):
    monkeypatch.setattr("llm_cost_router.providers.gemini_adapter.genai.Client", MagicMock(
        side_effect=ValueError("private credential or payload")))
    with pytest.raises(ProviderExecutionError) as caught:
        await GeminiAdapter(api_key="key").complete(provider_request)
    assert "private" not in str(caught.value)


@pytest.mark.asyncio
async def test_explicit_key_precedence_and_owned_cleanup(monkeypatch, fake_client, provider_request):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "settings-key")
    factory = MagicMock(return_value=fake_client)
    monkeypatch.setattr("llm_cost_router.providers.gemini_adapter.genai.Client", factory)
    adapter = GeminiAdapter(api_key="explicit-key")
    await adapter.complete(provider_request)
    assert factory.call_args.kwargs["api_key"] == "explicit-key"
    assert factory.call_args.kwargs["vertexai"] is False
    assert factory.call_args.kwargs["http_options"].retry_options.attempts == 1
    await adapter.aclose()
    await adapter.aclose()
    fake_client.aio.aclose.assert_awaited_once()
    fake_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_injected_client_remains_caller_owned(fake_client, provider_request):
    async with GeminiAdapter(client=fake_client) as adapter:
        await adapter.complete(provider_request)
    await adapter.aclose()
    fake_client.aio.aclose.assert_not_awaited()
    fake_client.close.assert_not_called()


@pytest.mark.asyncio
async def test_request_mapping_and_precedence(fake_client):
    req = ProviderRequest(
        model="m", prompt="ignored", system_instruction="first",
        messages=[ChatMessage(role="system", content="second"), ChatMessage(role="user", content="question"),
                  ChatMessage(role="assistant", content="prior"), ChatMessage(role="user", content="next")],
        temperature=0.5, max_tokens=123, stop_sequences=["end"], timeout=1.25,
        extra_params={"top_p": 0.8, "top_k": 3, "seed": 7}, request_id="r",
    )
    result = await GeminiAdapter(client=fake_client, default_timeout=10).complete(req)
    kw = fake_client.aio.models.generate_content.await_args.kwargs
    assert kw["model"] == "m"
    assert [(c.role, c.parts[0].text) for c in kw["contents"]] == [
        ("user", "question"), ("model", "prior"), ("user", "next")]
    cfg = kw["config"]
    assert cfg.system_instruction == "first\n\nsecond"
    assert (cfg.temperature, cfg.max_output_tokens, cfg.stop_sequences) == (0.5, 123, ["end"])
    assert (cfg.top_p, cfg.top_k, cfg.seed) == (0.8, 3, 7)
    assert cfg.http_options.timeout == 1250 and cfg.http_options.retry_options.attempts == 1
    assert cfg.automatic_continuation is False and cfg.automatic_function_calling.disable is True
    assert result.request_id == "r" and result.model == "actual-model"


@pytest.mark.asyncio
async def test_prompt_only_and_default_timeout(fake_client, provider_request):
    await GeminiAdapter(client=fake_client, default_timeout=2.5).complete(provider_request)
    kw = fake_client.aio.models.generate_content.await_args.kwargs
    assert kw["contents"][0].role == "user" and kw["contents"][0].parts[0].text == "hello"
    assert kw["config"].http_options.timeout == 2500


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [
    {"model": "other"}, {"contents": "other"}, {"systemInstruction": "secret"},
    {"temperature": 1}, {"max_output_tokens": 3}, {"stopSequences": ["x"]},
    {"stream": True}, {"Stream": False}, {"http_options": {"timeout": 1}},
    {"config": {"system_instruction": "override"}}, {"api_key": "key"},
    {"retry_options": {"attempts": 5}}, {"automatic_continuation": True}, {"TOP_P": 0.5},
])
async def test_unsupported_extras_rejected_before_client_acquisition(monkeypatch, params):
    factory = MagicMock()
    monkeypatch.setattr("llm_cost_router.providers.gemini_adapter.genai.Client", factory)
    with pytest.raises(UnsupportedCapabilityError):
        await GeminiAdapter(api_key="key").complete(ProviderRequest(model="m", prompt="p", extra_params=params))
    factory.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("messages", [
    [ChatMessage(role="system", content="only system")],
    [ChatMessage(role="user", content="a"), ChatMessage(role="system", content="late")],
    [ChatMessage(role="user", content="a", name="someone")],
    [ChatMessage.model_construct(role="tool", content="unsupported", name=None)],
])
async def test_unsupported_messages_rejected_before_upstream(fake_client, messages):
    with pytest.raises((UnsupportedCapabilityError, ProviderInvalidRequestError)):
        await GeminiAdapter(client=fake_client).complete(ProviderRequest(model="m", messages=messages))
    fake_client.aio.models.generate_content.assert_not_awaited()


@pytest.mark.asyncio
async def test_candidate_text_thoughts_and_usage(fake_client, provider_request):
    fake_client.aio.models.generate_content.return_value = types.GenerateContentResponse(
        model_version="version",
        candidates=[
            types.Candidate(content=types.Content(parts=[types.Part(text="one"), types.Part(text="hidden", thought=True),
                                                        types.Part(text="two")]), finish_reason="STOP"),
            types.Candidate(content=types.Content(parts=[types.Part(text="alternative")]), finish_reason="STOP"),
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=0, candidates_token_count=2, total_token_count=0,
            cached_content_token_count=3, thoughts_token_count=4, tool_use_prompt_token_count=5),
    )
    result = await GeminiAdapter(client=fake_client).complete(provider_request)
    assert result.content == "onetwo" and result.finish_reason == "STOP"
    assert result.provider == "gemini" and result.model == "version" and result.metadata["outcome"] == "completed"
    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.total_tokens) == (0, 2, 0)
    assert result.usage.raw_usage["thoughts_token_count"] == 4
    assert result.usage.raw_usage["cached_content_token_count"] == 3
    assert result.usage.raw_usage["tool_use_prompt_token_count"] == 5
    assert "raw_response" not in result.model_dump()


@pytest.mark.asyncio
@pytest.mark.parametrize("raw, outcome, finish", [
    (types.GenerateContentResponse(), "no_candidates", "NO_CANDIDATES"),
    (types.GenerateContentResponse(prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="SAFETY")),
     "blocked", "SAFETY"),
    (response("", "SAFETY"), "blocked", "SAFETY"),
    (response("partial", "MAX_TOKENS"), "truncated", "MAX_TOKENS"),
    (response("partial", "OTHER"), "incomplete", "OTHER"),
    (response("", "STOP"), "empty", "STOP"),
    (types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(parts=[types.Part(text="partial")]))]),
     "incomplete", None),
    (types.GenerateContentResponse(candidates=[types.Candidate(finish_reason="STOP")]), "empty", "STOP"),
    (types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(parts=[types.Part(
        function_call=types.FunctionCall(name="f", args={}))]), finish_reason="STOP")]), "non_text", "STOP"),
])
async def test_distinct_response_outcomes(fake_client, provider_request, raw, outcome, finish):
    fake_client.aio.models.generate_content.return_value = raw
    result = await GeminiAdapter(client=fake_client).complete(provider_request)
    assert result.metadata["outcome"] == outcome and result.finish_reason == finish
    assert result.usage is None


@pytest.mark.asyncio
async def test_missing_usage_fields_not_fabricated(fake_client, provider_request):
    fake_client.aio.models.generate_content.return_value = response(usage=types.GenerateContentResponseUsageMetadata())
    result = await GeminiAdapter(client=fake_client).complete(provider_request)
    assert result.usage.input_tokens is None and result.usage.output_tokens is None
    assert result.usage.total_tokens is None and result.usage.raw_usage == {}


@pytest.mark.asyncio
async def test_missing_model_version_falls_back_to_requested_model(fake_client, provider_request):
    fake_client.aio.models.generate_content.return_value = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text="ok")]), finish_reason="STOP")])
    result = await GeminiAdapter(client=fake_client).complete(provider_request)
    assert result.model == provider_request.model


@pytest.mark.asyncio
@pytest.mark.parametrize("code, exception, status", [
    (400, ProviderInvalidRequestError, 502), (401, ProviderAuthenticationError, 502),
    (403, ProviderAuthenticationError, 502), (408, ProviderTimeoutError, 504),
    (422, ProviderInvalidRequestError, 502), (429, ProviderRateLimitError, 429),
    (500, ProviderExecutionError, 502), (503, ProviderUnavailableError, 503),
    (504, ProviderTimeoutError, 504), (404, ProviderRequestError, 502),
])
async def test_sdk_status_mapping_is_safe(fake_client, provider_request, caplog, code, exception, status):
    fake_client.aio.models.generate_content.side_effect = errors.APIError(code, {"error": {"message": "PRIVATE PAYLOAD"}})
    with pytest.raises(exception) as caught:
        await GeminiAdapter(client=fake_client).complete(provider_request)
    assert caught.value.http_status == status
    assert "PRIVATE PAYLOAD" not in str(caught.value)
    assert "PRIVATE PAYLOAD" not in str(caught.value.to_problem_details())
    assert "PRIVATE PAYLOAD" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("upstream, expected", [
    (httpx.ReadTimeout("secret"), ProviderTimeoutError),
    (httpx.ConnectError("secret"), ProviderRequestError),
    (RuntimeError("secret"), ProviderExecutionError),
])
async def test_transport_errors_are_safe(fake_client, provider_request, upstream, expected):
    fake_client.aio.models.generate_content.side_effect = upstream
    with pytest.raises(expected) as caught:
        await GeminiAdapter(client=fake_client).complete(provider_request)
    assert "secret" not in str(caught.value)


@pytest.mark.asyncio
async def test_unclassified_sdk_error_without_status_is_safe(fake_client, provider_request):
    fake_client.aio.models.generate_content.side_effect = errors.APIError(0, {})
    with pytest.raises(ProviderRequestError):
        await GeminiAdapter(client=fake_client).complete(provider_request)


@pytest.mark.asyncio
async def test_timeout_and_cancellation(fake_client, provider_request):
    async def slow(**kwargs):
        await asyncio.sleep(1)
    fake_client.aio.models.generate_content.side_effect = slow
    with pytest.raises(ProviderTimeoutError):
        await GeminiAdapter(client=fake_client).complete(provider_request.model_copy(update={"timeout": 0.01}))
    fake_client.aio.models.generate_content.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await GeminiAdapter(client=fake_client).complete(provider_request)


@pytest.mark.asyncio
async def test_real_sdk_transport_attempt_count(monkeypatch, provider_request):
    calls = []
    def fail(req):
        calls.append(req)
        return httpx.Response(503, json={"error": {"code": 503, "message": "unavailable"}})
    async_http = httpx.AsyncClient(transport=httpx.MockTransport(fail))
    real_client = genai.Client(api_key="dummy", http_options=types.HttpOptions(
        httpx_async_client=async_http, retry_options=types.HttpRetryOptions(attempts=1)))
    monkeypatch.setattr("llm_cost_router.providers.gemini_adapter.genai.Client", MagicMock(return_value=real_client))
    adapter = GeminiAdapter(api_key="dummy")
    try:
        with pytest.raises(ProviderUnavailableError):
            await adapter.complete(provider_request)
        assert len(calls) == 1
    finally:
        await adapter.aclose()
        await async_http.aclose()
        monkeypatch.undo()
        del adapter, real_client
        gc.collect()
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_real_sdk_does_not_auto_continue(monkeypatch, provider_request):
    calls = []
    def respond(req):
        calls.append(req)
        return httpx.Response(200, json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": "partial"}]},
                            "finishReason": "CONTINUATION", "continuationToken": "next"}],
        })
    async_http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    real_client = genai.Client(api_key="dummy", http_options=types.HttpOptions(
        httpx_async_client=async_http, retry_options=types.HttpRetryOptions(attempts=1)))
    monkeypatch.setattr("llm_cost_router.providers.gemini_adapter.genai.Client", MagicMock(return_value=real_client))
    adapter = GeminiAdapter(api_key="dummy")
    try:
        result = await adapter.complete(provider_request)
        assert len(calls) == 1
        assert result.content == "partial" and result.metadata["outcome"] == "incomplete"
    finally:
        await adapter.aclose()
        await async_http.aclose()
        monkeypatch.undo()
        del adapter, real_client
        gc.collect()
        await asyncio.sleep(0)
