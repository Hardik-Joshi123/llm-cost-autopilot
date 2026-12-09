from datetime import UTC, datetime, timedelta
from decimal import Decimal
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from llm_cost_router import settings
from llm_cost_router.api import routes
from llm_cost_router.api.app import create_app
from llm_cost_router.core.exceptions import ProviderTimeoutError
from llm_cost_router.cost.activation import PricingConfiguration
from llm_cost_router.cost.pricing import PricingContext
from llm_cost_router.providers.interface import ProviderResponse, ProviderResponseChunk, TokenUsage
from test_cost_calculation import config
from test_pricing_activation import APPROVAL, CONTEXT, START
from test_provider_streaming import EventSource, sdk_client
from test_streaming_gateway import rows, sse

pytestmark = pytest.mark.integration

OPENAI = "gpt-4o-mini"
RATE_TEST_USAGE = {
    "prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200,
    "prompt_tokens_details": {"cached_tokens": 400}, "completion_tokens_details": {"reasoning_tokens": 50},
}


def write_pricing(monkeypatch, tmp_path, *, provider="openai", model=OPENAI, context=CONTEXT, records=()):
    configuration = PricingConfiguration.model_validate({
        "executions": [{"provider": provider, "native_model": model, "context": context}],
        "records": records,
    })
    path = tmp_path / "approved-pricing.json"
    path.write_text(configuration.model_dump_json(), encoding="utf8")
    monkeypatch.setattr(settings, "PRICING_CONFIG_PATH", path)


def priced_record(**data):
    return config(model=OPENAI, application_approved_at=APPROVAL, effective_from=START, **data)


def test_json_and_sse_costs_use_dispatch_version_and_real_openai_usage(monkeypatch, tmp_path):
    old = priced_record(id="before", effective_until=START + timedelta(seconds=2))
    new = priced_record(id="after", rates={"standard_input": "100", "standard_output": "100", "cached_input": "100"})
    new = type(new).model_validate({**new.model_dump(), "effective_from": old.effective_until})
    write_pricing(monkeypatch, tmp_path, records=(old, new))
    now = START
    order = []

    class Clock:
        @staticmethod
        def now(tz):
            assert tz is UTC
            return now

    original_estimate = routes.estimate_cost
    original_actual = routes.calculate_actual_cost

    def estimate(*args, **kwargs):
        order.append("estimate")
        return original_estimate(*args, **kwargs)

    def actual(*args, **kwargs):
        order.append("actual")
        return original_actual(*args, **kwargs)

    monkeypatch.setattr(routes, "datetime", Clock)
    monkeypatch.setattr(routes, "estimate_cost", estimate)
    monkeypatch.setattr(routes, "calculate_actual_cost", actual)
    verifier = AsyncMock()
    monkeypatch.setattr(routes, "verify_response", verifier)
    unary = ChatCompletion.model_validate({
        "id": "fixture", "object": "chat.completion", "model": OPENAI, "created": 1, "service_tier": "default",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "answer"}, "finish_reason": "length"}],
        "usage": RATE_TEST_USAGE,
    })
    chunks = [ChatCompletionChunk.model_validate({
        "id": "fixture", "object": "chat.completion.chunk", "model": OPENAI, "created": 1, "service_tier": tier,
        "choices": choices, "usage": usage,
    }) for tier, choices, usage in [
        ("default", [{"index": 0, "delta": {"content": "answer"}, "finish_reason": "length"}], None),
        (None, [], RATE_TEST_USAGE),
    ]]
    source = EventSource(chunks)
    provider_client, send = sdk_client("openai", source)

    async def request_upstream(**kwargs):
        nonlocal now
        order.append("generation")
        now = START + timedelta(seconds=3)
        return source if kwargs.get("stream") else unary

    send.side_effect = request_upstream
    app = create_app()
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.providers["openai"], "_get_client", lambda: provider_client)
        now = START
        one = client.post("/v1/completions", json={"prompt": "hello", "max_tokens": 200})
        now = START
        stream = client.post("/v1/completions", json={"prompt": "hello", "max_tokens": 200, "stream": True})

    assert one.status_code == stream.status_code == 200
    events = sse(stream.text)
    assert [name for name, _ in events] == ["delta", "final"]
    assert "financial" not in events[0][1]
    financial = one.json()["financial"]
    assert financial == events[-1][1]["financial"]
    assert events[-1][1]["request_id"] == stream.headers["x-request-id"]
    assert events[-1][1]["trace_id"] == stream.headers["x-trace-id"]
    assert isinstance(financial["estimate"]["total"], str)
    assert financial["estimate"]["output_basis"] == "request_limit"
    assert financial["estimate"]["cache_scenario"] == "no_cache"
    assert financial["estimate"]["pricing_record_id"] == "before"
    actual_amount = financial["foreground_token_cost"]
    assert actual_amount["pricing_record_id"] == "before" and actual_amount["status"] == "calculated"
    assert Decimal(actual_amount["total"]) == Decimal("0.0030")
    assert actual_amount["scope"] == "foreground_api_token_charges"
    assert order == ["estimate", "generation", "actual"] * 2 and send.await_count == 2 and source.closed
    assert len(rows()) == 2 and all(row == (1000, 200, None, None) for row in rows())
    assert one.json()["cost_usd"] is None and verifier.await_count == 2


@pytest.mark.parametrize(("outcome", "identity", "expected"), [
    ("blocked", OPENAI, "calculated"),
    ("truncated", "unknown-snapshot", "unresolved_pricing"),
    ("completed", None, "model_unresolved"),
])
def test_gateway_preserves_blocked_usage_and_exact_identity(monkeypatch, tmp_path, outcome, identity, expected):
    start = datetime(2025, 1, 1, tzinfo=UTC)
    price = config(model=OPENAI, effective_from=start, application_approved_at=start)
    write_pricing(monkeypatch, tmp_path, records=(price,))
    monkeypatch.setattr(routes, "verify_response", AsyncMock())
    async def complete(request):
        return ProviderResponse(
            provider="openai", model=identity or request.model, reported_model=identity, content="generated",
            usage=TokenUsage(input_tokens=10, output_tokens=3, raw_usage={"prompt_tokens_details": {"cached_tokens": 0}}),
            metadata={"outcome": outcome},
        )

    app = create_app()
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.providers["openai"], "complete", complete)
        response = client.post("/v1/completions", json={"prompt": "hi"})
    assert response.status_code == 200
    result = response.json()
    actual = result["financial"]["foreground_token_cost"]
    assert actual["status"] == expected and actual["reported_model"] == identity
    assert (actual["total"] is not None) == (expected == "calculated")
    if outcome == "blocked":
        assert result["output"] == "" and result["usage"]["output_tokens"] == 3
    assert result["cost_usd"] is not None and len(rows()) == 1


def test_gateway_unknown_cost_preserves_success_and_rejects_client_overrides(monkeypatch):
    monkeypatch.setattr(settings, "PRICING_CONFIG_PATH", None)
    monkeypatch.setattr(routes, "verify_response", AsyncMock())
    complete = AsyncMock(return_value=ProviderResponse(
        provider="openai", model=OPENAI, reported_model=OPENAI, content="answer", metadata={"outcome": "completed"},
    ))
    app = create_app()
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.providers["openai"], "complete", complete)
        invalid = client.post("/v1/completions", json={"prompt": "hi", "financial": {"currency": "USD", "zero": True}})
        good = client.post("/v1/completions", json={"prompt": "hi"})
    assert invalid.status_code == 422 and "zero" not in invalid.text and good.status_code == 200
    financial = good.json()["financial"]
    assert financial["estimate"]["status"] == "unresolved" and financial["estimate"]["total"] is None
    assert financial["foreground_token_cost"]["status"] == "missing_usage"
    assert financial["foreground_token_cost"]["total"] is None
    complete.assert_awaited_once()


def test_gateway_stream_error_keeps_estimate_separate_from_missing_usage(monkeypatch, tmp_path):
    start = datetime(2025, 1, 1, tzinfo=UTC)
    write_pricing(monkeypatch, tmp_path, records=(config(model=OPENAI, effective_from=start,
                                                       application_approved_at=start),))
    close = AsyncMock()
    async def stream(request):
        try:
            yield ProviderResponseChunk(delta="text")
            raise ProviderTimeoutError("sensitive provider diagnostic")
        finally:
            await close()

    app = create_app()
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.providers["openai"], "stream", stream)
        response = client.post("/v1/completions", json={"prompt": "hi", "stream": True})
    events = sse(response.text)
    assert [name for name, _ in events] == ["delta", "error"]
    assert "sensitive" not in response.text
    amounts = events[-1][1]["financial"]
    assert amounts["estimate"]["total"] is not None
    assert amounts["foreground_token_cost"]["status"] == "missing_usage"
    assert amounts["foreground_token_cost"]["total"] is None
    close.assert_awaited_once()
    assert len(rows()) == 1 and rows()[0][:3] == (None, None, None)


def test_gateway_uses_operator_local_evidence_without_pricing_infrastructure(monkeypatch, tmp_path):
    from llm_cost_router.models.registry import MODEL_REGISTRY
    from llm_cost_router.models.types import ModelConfig

    native = "trusted-fixture:latest"
    model = ModelConfig.model_validate({
        **MODEL_REGISTRY[OPENAI].model_dump(), "id": "local-fixture", "provider": "ollama", "provider_model_name": native,
        "capabilities": {"supported": ["completion", "streaming", "max_tokens"]},
    })
    monkeypatch.setitem(MODEL_REGISTRY, model.id, model)
    monkeypatch.setattr(routes, "verify_response", AsyncMock())
    write_pricing(monkeypatch, tmp_path, provider="ollama", model=native,
                  context=PricingContext(execution="operator_confirmed_local"))
    outgoing = []
    def handler(request):
        outgoing.append(request)
        return httpx.Response(200, json={
            "model": native, "done": True, "done_reason": "stop", "message": {"role": "assistant", "content": "answer"},
            "prompt_eval_count": 11, "prompt_eval_cached_count": 8, "eval_count": 18,
        })

    app = create_app()
    with TestClient(app) as client:
        import asyncio
        transport = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(app.state.providers["ollama"], "_get_client", lambda: transport)
        try:
            assert client.put("/v1/routing-config", json={
                "routing": dict.fromkeys(("tier_1", "tier_2", "tier_3"), model.id),
            }).status_code == 200
            response = client.post("/v1/completions", json={"prompt": "hi"})
        finally:
            asyncio.run(transport.aclose())
    assert response.status_code == 200 and len(outgoing) == 1
    assert json.loads(outgoing[0].content)["model"] == native
    actual = response.json()["financial"]["foreground_token_cost"]
    assert actual["status"] == "local_no_api_charge" and actual["total"] == "0"
    assert actual["separate_charges"] == ["infrastructure_cost_unobserved"]



@pytest.mark.parametrize(("provider", "native", "expected"), [
    ("anthropic", "claude-finance-fixture", "0.00334"),
    ("gemini", "gemini-finance-fixture", "0.0034"),
])
def test_gateway_calculates_anthropic_and_gemini_adapters(monkeypatch, tmp_path, provider, native, expected):
    from types import SimpleNamespace

    from anthropic.types import Message
    from google.genai import types

    from llm_cost_router.models.registry import MODEL_REGISTRY
    from llm_cost_router.models.types import ModelConfig

    model = ModelConfig.model_validate({
        **MODEL_REGISTRY[OPENAI].model_dump(), "id": "finance-fixture", "provider": provider, "provider_model_name": native,
        "capabilities": {"supported": ["completion", "max_tokens"]},
    })
    monkeypatch.setitem(MODEL_REGISTRY, model.id, model)
    monkeypatch.setattr(routes, "verify_response", AsyncMock())
    start = datetime(2025, 1, 1, tzinfo=UTC)
    write_pricing(monkeypatch, tmp_path, provider=provider, model=native, records=(
        config(provider, native, effective_from=start, application_approved_at=start),
    ))
    if provider == "anthropic":
        generate = AsyncMock(return_value=Message.model_validate({
            "id": "fixture", "type": "message", "role": "assistant", "model": native,
            "content": [{"type": "text", "text": "answer"}], "stop_reason": "max_tokens",
            "usage": {
                "input_tokens": 600, "output_tokens": 200, "cache_read_input_tokens": 400, "cache_creation_input_tokens": 100,
                "cache_creation": {"ephemeral_5m_input_tokens": 60, "ephemeral_1h_input_tokens": 40},
                "service_tier": "standard", "inference_geo": "global",
            },
        }))
        sdk = SimpleNamespace(messages=SimpleNamespace(create=generate))
    else:
        generate = AsyncMock(return_value=types.GenerateContentResponse.model_validate({
            "model_version": native, "candidates": [{"content": {"parts": [{"text": "answer"}]}, "finish_reason": "STOP"}],
            "usage_metadata": {"prompt_token_count": 1000, "cached_content_token_count": 400, "candidates_token_count": 200,
                               "thoughts_token_count": 50, "tool_use_prompt_token_count": 0, "total_token_count": 1250},
        }))
        sdk = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    app = create_app()
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.providers[provider], "_get_client", lambda: sdk)
        assert client.put("/v1/routing-config", json={
            "routing": dict.fromkeys(("tier_1", "tier_2", "tier_3"), model.id),
        }).status_code == 200
        response = client.post("/v1/completions", json={"prompt": "hello"})
    assert response.status_code == 200
    actual = response.json()["financial"]["foreground_token_cost"]
    assert actual["status"] == "calculated" and Decimal(actual["total"]) == Decimal(expected)
    assert ("cache_storage_unobserved" in actual["separate_charges"]) is (provider == "gemini")
    assert len(rows()) == 1 and rows()[0][2] is None
    generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_financial_finalization_on_real_asgi_disconnect_is_once_and_unknown(monkeypatch):
    import asyncio

    from test_streaming_gateway import scope

    first_delta = asyncio.Event()
    received_body = False
    recorded = []
    events = []
    calculate = routes.calculate_actual_cost

    def observe(*args, **kwargs):
        result = calculate(*args, **kwargs)
        recorded.append(result)
        return result

    monkeypatch.setattr(routes, "calculate_actual_cost", observe)

    async def receive():
        nonlocal received_body
        if not received_body:
            received_body = True
            return {"type": "http.request", "body": b'{"prompt":"hi","stream":true}', "more_body": False}
        await first_delta.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        events.append(message)
        if b"event: delta" in message.get("body", b""):
            first_delta.set()
            await asyncio.Event().wait()

    closed = False

    async def stream(request):
        nonlocal closed
        try:
            yield ProviderResponseChunk(delta="partial")
            await asyncio.Event().wait()
        finally:
            closed = True

    app = create_app()
    async with app.router.lifespan_context(app):
        monkeypatch.setattr(app.state.providers["openai"], "stream", stream)
        await asyncio.wait_for(app(scope(), receive, send), timeout=5)
    assert closed and first_delta.is_set()
    assert len(recorded) == len(rows()) == 1
    assert recorded[0].status == "missing_usage" and recorded[0].total is None
    assert rows()[0] == (None, None, None, "[OPENAI] STREAM_CANCELLED")
    assert all(b"event: final" not in event.get("body", b"") for event in events)
