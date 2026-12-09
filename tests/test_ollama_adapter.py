"""Offline Ollama contract tests using the real HTTPX request pipeline."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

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
from llm_cost_router.providers import OllamaAdapter
from llm_cost_router.providers.base import OllamaAdapter as BaseExport
from llm_cost_router.providers.interface import BaseProvider, ChatMessage, ProviderCapability, ProviderRequest

pytestmark = [pytest.mark.unit, pytest.mark.providers]


def valid_response(**changes):
    return {"model": "llama:actual", "message": {"role": "assistant", "content": "hello"},
            "done": True, "done_reason": "stop", **changes}


@pytest.fixture
def stub():
    state = {"requests": [], "status": 200, "body": valid_response(), "headers": {}, "error": None}
    def handler(req):
        state["requests"].append(req)
        if state["error"]:
            raise state["error"]
        return httpx.Response(state["status"], json=state["body"], headers=state["headers"])
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True)
    state["client"] = client
    try:
        yield state
    finally:
        asyncio.run(client.aclose())


@pytest.fixture
def sample_request():
    return ProviderRequest(model="llama:latest", prompt="hi", request_id="id-1")


def test_public_exports_and_capabilities():
    assert OllamaAdapter is BaseExport and issubclass(OllamaAdapter, BaseProvider)
    caps = OllamaAdapter().get_capabilities()
    assert {ProviderCapability.CHAT, ProviderCapability.COMPLETION, ProviderCapability.SYSTEM_INSTRUCTION} <= caps
    assert ProviderCapability.STREAMING in caps
    assert not caps.intersection({ProviderCapability.VISION, ProviderCapability.TOOLS})


@pytest.mark.asyncio
async def test_lazy_initialization_and_close_before_first_call(monkeypatch, sample_request):
    factory = MagicMock()
    monkeypatch.setattr("llm_cost_router.providers.ollama_adapter.httpx.AsyncClient", factory)
    adapter = OllamaAdapter()
    assert not factory.called
    await adapter.aclose()
    await adapter.aclose()
    assert not factory.called
    with pytest.raises(ProviderExecutionError):
        await adapter.complete(sample_request)
    assert not await adapter.check_health()


@pytest.mark.asyncio
async def test_owned_client_closes_once(monkeypatch, sample_request):
    client = MagicMock()
    client.post = AsyncMock(return_value=httpx.Response(200, json=valid_response()))
    client.aclose = AsyncMock()
    factory = MagicMock(return_value=client)
    monkeypatch.setattr("llm_cost_router.providers.ollama_adapter.httpx.AsyncClient", factory)
    async with OllamaAdapter() as adapter:
        await adapter.complete(sample_request)
    await adapter.aclose()
    factory.assert_called_once_with(follow_redirects=False, trust_env=False)
    client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_injected_client_not_closed(stub, sample_request):
    async with OllamaAdapter(client=stub["client"]) as adapter:
        await adapter.complete(sample_request)
    await adapter.aclose()
    assert not stub["client"].is_closed


@pytest.mark.asyncio
async def test_prompt_mapping_and_default_timeout(stub, sample_request):
    adapter = OllamaAdapter(base_url="http://ollama.internal:11434", default_timeout=4.0, client=stub["client"])
    result = await adapter.complete(sample_request)
    req = stub["requests"][0]
    assert str(req.url) == "http://ollama.internal:11434/api/chat"
    assert req.method == "POST"
    assert json.loads(req.content) == {"model": "llama:latest", "messages": [{"role": "user", "content": "hi"}],
                                       "stream": False, "options": {}}
    assert req.extensions["timeout"]["read"] == 4.0
    assert result.provider == "ollama" and result.model == "llama:actual" and result.request_id == "id-1"
    assert result.metadata["outcome"] == "completed" and result.latency_ms >= 0
    assert "raw_response" not in result.model_dump()


@pytest.mark.asyncio
async def test_messages_and_options(stub):
    req = ProviderRequest(
        model="example/model:1", prompt="ignored", system_instruction="top",
        messages=[ChatMessage(role="system", content="rules"), ChatMessage(role="user", content="question"),
                  ChatMessage(role="assistant", content="earlier"), ChatMessage(role="user", content="again")],
        temperature=0, max_tokens=42, stop_sequences=["stop"], timeout=1.2,
        extra_params={"top_p": 0.7, "top_k": 10, "seed": 0},
    )
    await OllamaAdapter(client=stub["client"]).complete(req)
    sent = stub["requests"][0]
    body = json.loads(sent.content)
    assert body["messages"] == [{"role": "system", "content": "top"}, {"role": "system", "content": "rules"},
                                {"role": "user", "content": "question"}, {"role": "assistant", "content": "earlier"},
                                {"role": "user", "content": "again"}]
    assert body["options"] == {"top_p": 0.7, "top_k": 10, "seed": 0, "temperature": 0,
                               "num_predict": 42, "stop": ["stop"]}
    assert sent.extensions["timeout"]["connect"] == 1.2


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [
    {"model": "other"}, {"messages": []}, {"stream": False}, {"Stream": True},
    {"options": {"temperature": 1}}, {"num_predict": 9}, {"temperature": 1}, {"stop": ["x"]},
    {"url": "http://elsewhere"}, {"base_url": "http://elsewhere"}, {"headers": {}}, {"follow_redirects": True},
    {"tools": []}, {"images": []}, {"format": "json"}, {"topP": 0.5}, {"think": True},
])
async def test_overrides_rejected_before_client_creation(monkeypatch, params):
    factory = MagicMock()
    monkeypatch.setattr("llm_cost_router.providers.ollama_adapter.httpx.AsyncClient", factory)
    with pytest.raises(UnsupportedCapabilityError):
        await OllamaAdapter().complete(ProviderRequest(model="m", prompt="p", extra_params=params))
    factory.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [{"top_p": 1.1}, {"top_p": float("nan")}, {"top_k": -1},
                                    {"top_k": True}, {"seed": "bad"}])
async def test_invalid_allowed_options_are_local_errors(stub, params):
    with pytest.raises(ProviderInvalidRequestError):
        await OllamaAdapter(client=stub["client"]).complete(ProviderRequest(model="m", prompt="p", extra_params=params))
    assert stub["requests"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["model:cloud", "model-cloud", "http://example.com/model", "../model", "x?y"])
async def test_model_cannot_redirect_or_select_conventional_cloud(stub, model):
    with pytest.raises(ProviderInvalidRequestError):
        await OllamaAdapter(client=stub["client"]).complete(ProviderRequest(model=model, prompt="p"))
    assert stub["requests"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [ChatMessage(role="user", content="x", name="name"),
                                    ChatMessage.model_construct(role="tool", content="x", name=None)])
async def test_unsupported_messages_rejected(stub, message):
    with pytest.raises(UnsupportedCapabilityError):
        await OllamaAdapter(client=stub["client"]).complete(ProviderRequest(model="m", messages=[message]))
    assert stub["requests"] == []


@pytest.mark.parametrize("url", ["", "file:///tmp", "http://user:pass@host", "http://host/path", "http://host?",
                                 "http://host#", "http://host?query=x", "http://bad host", "http://host:99999"])
def test_invalid_operator_origins_rejected(url):
    with pytest.raises(ValueError):
        OllamaAdapter(base_url=url)


def test_setting_and_explicit_origin(monkeypatch):
    monkeypatch.setattr(settings, "OLLAMA_BASE_URL", "http://settings:11434")
    assert OllamaAdapter()._base_url == "http://settings:11434"
    assert OllamaAdapter(base_url="http://explicit:11434/")._base_url == "http://explicit:11434"


@pytest.mark.asyncio
async def test_zero_and_extended_usage(stub, sample_request):
    stub["body"] = valid_response(prompt_eval_count=0, eval_count=0, total_duration=0, load_duration=15,
                                  prompt_eval_cached_count=2, prompt_eval_duration=4, eval_duration=6)
    result = await OllamaAdapter(client=stub["client"]).complete(sample_request)
    assert result.usage.input_tokens == result.usage.output_tokens == result.usage.total_tokens == 0
    assert result.usage.raw_usage == {"prompt_eval_count": 0, "eval_count": 0, "prompt_eval_cached_count": 2}
    assert result.metadata["total_duration"] == 0 and result.metadata["prompt_eval_cached_count"] == 2


@pytest.mark.asyncio
async def test_missing_usage_and_model_fallback(stub, sample_request):
    stub["body"] = {"message": {"role": "assistant", "content": "ok"}, "done": True, "eval_count": 2}
    result = await OllamaAdapter(client=stub["client"]).complete(sample_request)
    assert result.model == sample_request.model and result.usage.input_tokens is None
    assert result.usage.output_tokens == 2 and result.usage.total_tokens is None
    del stub["body"]["eval_count"]
    assert (await OllamaAdapter(client=stub["client"]).complete(sample_request)).usage is None


@pytest.mark.asyncio
@pytest.mark.parametrize("changes, outcome", [
    ({"done": False}, "incomplete"), ({"done_reason": "length"}, "truncated"),
    ({"done_reason": "unexpected"}, "incomplete"),
    ({"message": {"role": "assistant", "content": ""}}, "empty"),
])
async def test_nonstandard_response_outcomes(stub, sample_request, changes, outcome):
    stub["body"] = valid_response(**changes)
    result = await OllamaAdapter(client=stub["client"]).complete(sample_request)
    assert result.metadata["outcome"] == outcome


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [None, [], {}, {"done": False}, {"done": 1, "message": {}},
    valid_response(message={"role": "assistant", "content": 3}),
    valid_response(message={"role": "user", "content": "x"}),
    valid_response(message={"role": "assistant", "content": "", "tool_calls": [{"name": "x"}]}),
    valid_response(model=12), valid_response(done_reason=3), valid_response(eval_count=-1),
    valid_response(eval_count=True), valid_response(total_duration="10")])
async def test_malformed_or_unsupported_response_is_safe(stub, sample_request, body):
    stub["body"] = body
    with pytest.raises(ProviderExecutionError) as exc:
        await OllamaAdapter(client=stub["client"]).complete(sample_request)
    assert "malformed" in str(exc.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("status, error, mapped", [
    (302, ProviderRequestError, 502), (400, ProviderInvalidRequestError, 502),
    (401, ProviderAuthenticationError, 502), (403, ProviderAuthenticationError, 502),
    (404, ProviderRequestError, 502), (408, ProviderTimeoutError, 504),
    (422, ProviderInvalidRequestError, 502), (429, ProviderRateLimitError, 429),
    (500, ProviderExecutionError, 502), (503, ProviderUnavailableError, 503), (504, ProviderTimeoutError, 504)])
async def test_http_errors_do_not_leak_and_never_retry(stub, sample_request, caplog, status, error, mapped):
    stub.update(status=status, body={"error": "secret upstream payload"}, headers={"location": "http://other.test/"})
    with pytest.raises(error) as caught:
        await OllamaAdapter(client=stub["client"]).complete(sample_request)
    assert caught.value.http_status == mapped
    assert "secret upstream payload" not in str(caught.value.to_problem_details()) + str(caught.value) + caplog.text
    assert len(stub["requests"]) == 1


@pytest.mark.asyncio
async def test_invalid_json_is_mapped(sample_request):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=b"not json"))) as client:
        with pytest.raises(ProviderExecutionError):
            await OllamaAdapter(client=client).complete(sample_request)


@pytest.mark.asyncio
@pytest.mark.parametrize("error, expected", [(httpx.ConnectError("secret"), ProviderUnavailableError),
                                            (httpx.ReadTimeout("secret"), ProviderTimeoutError)])
async def test_transport_errors(stub, sample_request, error, expected):
    stub["error"] = error
    with pytest.raises(expected) as caught:
        await OllamaAdapter(client=stub["client"]).complete(sample_request)
    assert "secret" not in str(caught.value) and len(stub["requests"]) == 1


@pytest.mark.asyncio
async def test_deadline_and_cancellation(sample_request):
    async def slow(req):
        await asyncio.sleep(2)
        return httpx.Response(200, json=valid_response())
    async with httpx.AsyncClient(transport=httpx.MockTransport(slow)) as client:
        adapter = OllamaAdapter(client=client)
        with pytest.raises(ProviderTimeoutError):
            await adapter.complete(sample_request.model_copy(update={"timeout": 0.01}))
        task = asyncio.create_task(adapter.complete(sample_request))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_health_only_lists_models_without_redirect(stub):
    stub["body"] = {"models": []}
    adapter = OllamaAdapter(base_url="http://ollama.internal:11434", client=stub["client"])
    assert await adapter.check_health()
    assert [(r.method, str(r.url)) for r in stub["requests"]] == [("GET", "http://ollama.internal:11434/api/tags")]
    stub.update(status=302, headers={"location": "http://other.test/"})
    assert not await adapter.check_health()
    assert len(stub["requests"]) == 2
    stub.update(status=200, body={"models": "invalid"})
    assert not await adapter.check_health()
    stub["error"] = httpx.ConnectError("unavailable")
    assert not await adapter.check_health()


@pytest.mark.asyncio
async def test_health_timeout_is_bounded():
    async def slow(req):
        await asyncio.sleep(2)
        return httpx.Response(200, json={"models": []})
    async with httpx.AsyncClient(transport=httpx.MockTransport(slow)) as client:
        assert not await OllamaAdapter(default_timeout=0.01, client=client).check_health()
