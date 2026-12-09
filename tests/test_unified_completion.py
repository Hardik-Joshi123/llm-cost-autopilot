import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from anthropic.types import Message, TextBlock, Usage
from fastapi.testclient import TestClient
from google.genai import types
from openai.types.chat import ChatCompletion

from llm_cost_router import settings
from llm_cost_router.api.app import create_app
from llm_cost_router.core.exceptions import ProviderInvalidRequestError, ProviderRateLimitError, ProviderTimeoutError
from llm_cost_router.core.request_context import current_request
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.models.types import ModelConfig, Tier
from llm_cost_router.providers import AnthropicAdapter, GeminiAdapter, OllamaAdapter, OpenAIAdapter
from llm_cost_router.providers.interface import ProviderResponse, TokenUsage
from llm_cost_router.storage.db import get_connection
from llm_cost_router.storage.stats import compute_daily_series

pytestmark = [pytest.mark.integration, pytest.mark.api]


def install_model(monkeypatch, provider):
    model = ModelConfig(id="fixture-model", provider=provider, provider_model_name="selected:latest",
                        quality_tier=Tier.TIER_1, max_output_tokens=17,
                        capabilities={"supported": ["chat", "completion", "system_instruction",
                                                    "max_tokens", "stop_sequences"]},
                        cost_per_input_token=0.001, cost_per_output_token=0.002)
    monkeypatch.setitem(MODEL_REGISTRY, model.id, model)
    return {"routing": dict.fromkeys(("tier_1", "tier_2", "tier_3"), model.id)}


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "ollama"])
async def test_real_async_adapters_through_active_route(monkeypatch, provider):
    routing = install_model(monkeypatch, provider)
    app = create_app()
    wire = []

    def ollama_response(request):
        wire.append(json.loads(request.content))
        assert request.url.path == "/api/chat"
        return httpx.Response(200, json={
            "model": "actual", "done": True, "done_reason": "stop",
            "message": {"role": "assistant", "content": "answer", "thinking": "private thought"},
            "prompt_eval_count": 0, "eval_count": 2,
        })

    openai_response = ChatCompletion.model_validate({
        "id": "provider-id", "created": 0, "model": "actual", "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "answer"}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 2, "total_tokens": 2},
    })
    anthropic_response = Message(
        id="provider-id", content=[TextBlock(type="text", text="answer")], model="actual", role="assistant",
        type="message", stop_reason="end_turn",
        usage=Usage(input_tokens=0, output_tokens=2, cache_creation_input_tokens=0, cache_read_input_tokens=0),
    )
    gemini_response = types.GenerateContentResponse(
        model_version="actual",
        candidates=[types.Candidate(finish_reason="STOP", content=types.Content(parts=[types.Part(text="answer")]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=0, candidates_token_count=2, total_token_count=2,
        ),
    )
    send = AsyncMock(return_value={"openai": openai_response, "anthropic": anthropic_response,
                                  "gemini": gemini_response}.get(provider))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
        httpx.AsyncClient(transport=httpx.MockTransport(ollama_response)) as local,
    ):
        sdk = {
            "openai": SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=send))),
            "anthropic": SimpleNamespace(messages=SimpleNamespace(create=send)),
            "gemini": SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=send))),
            "ollama": local,
        }
        adapter = app.state.providers[provider]
        monkeypatch.setattr(adapter, "_get_client", lambda: sdk[provider])
        assert (await client.put("/v1/routing-config", json=routing)).status_code == 200
        response = await client.post("/v1/completions", json={
            "messages": [{"role": "user", "content": "a private question"}],
            "system_instruction": "a private instruction", "max_tokens": 8, "stop_sequences": ["end"],
        })
    assert response.status_code == 200
    body = response.json()
    assert (body["model_used"], body["model"], body["provider"]) == ("fixture-model", "actual", provider)
    assert (body["output"], body["outcome"]) == ("answer", "completed")
    assert body["request_id"] == response.headers["x-request-id"]
    assert body["trace_id"] == response.headers["x-trace-id"]
    assert (body["input_tokens"], body["output_tokens"], body["usage"]["total_tokens"]) == (0, 2, 2)
    assert body["cost_usd"] == pytest.approx(0.004)
    assert "private" not in response.text and "provider-id" not in response.text
    if provider == "ollama":
        assert len(wire) == 1 and wire[0]["model"] == "selected:latest"
        assert wire[0]["options"]["num_predict"] == 8 and wire[0]["stream"] is False
    else:
        send.assert_awaited_once()
        assert send.await_args.kwargs["model"] == "selected:latest"


@pytest.mark.parametrize("outcome", ["completed", "truncated", "blocked", "empty", "incomplete", "non_text", "no_candidates"])
def test_outcomes_partial_usage_and_claims(monkeypatch, outcome):
    verifier = AsyncMock()
    monkeypatch.setattr("llm_cost_router.api.routes.verify_response", verifier)
    app = create_app()
    with TestClient(app) as client:
        send = AsyncMock(return_value=ProviderResponse(
            provider="openai", model="actual", content="partial" if outcome not in ("empty", "no_candidates") else "",
            usage=TokenUsage(output_tokens=0, total_source="unknown"), metadata={"outcome": outcome},
            raw_response={"hidden": "private raw payload"},
        ))
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        response = client.post("/v1/completions", json={"prompt": "hello"})
        stats = client.get("/v1/stats").json()
    assert response.status_code == 200
    body = response.json()
    assert body["outcome"] == outcome and "private" not in response.text
    assert body["output"] == ("" if outcome in ("blocked", "empty", "no_candidates") else "partial")
    assert (body["input_tokens"], body["output_tokens"], body["cost_usd"]) == (None, 0, None)
    assert stats["total_requests"] == stats["unpriced_requests"] == 1
    assert stats["baseline_cost_usd"] == 0 and compute_daily_series()[0].unpriced_requests == 1
    request = send.await_args.args[0]
    assert (request.request_id, request.trace_id) == (body["request_id"], body["trace_id"])
    assert request.max_tokens == 1024
    send.assert_awaited_once()
    assert verifier.await_count == int(outcome in ("completed", "truncated"))
    with get_connection() as conn:
        assert conn.execute("SELECT input_tokens, output_tokens, cost_usd FROM request_log").fetchone() == (None, 0, None)


@pytest.mark.parametrize("error,status", [
    (ProviderInvalidRequestError("private upstream", http_status=502), 502),
    (ProviderRateLimitError("private upstream"), 429),
    (ProviderTimeoutError("private upstream"), 504),
])
def test_async_errors_use_problem_details(monkeypatch, error, status):
    app = create_app()
    with TestClient(app) as client:
        send = AsyncMock(side_effect=error)
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        response = client.post("/v1/completions", json={"prompt": "hello"})
    assert response.status_code == status
    assert response.json()["request_id"] == response.headers["x-request-id"]
    assert "private upstream" not in response.text
    send.assert_awaited_once()


def test_preflight_validation_missing_credentials_and_missing_configuration(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", None)
    app = create_app()
    with TestClient(app) as client:
        def complete(**body):
            return client.post("/v1/completions", json={"prompt": "hello", **body})

        assert complete(max_tokens=1025).status_code == 400
        assert complete(extra_params={"headers": {"authorization": "secret"}}).status_code == 422
        assert complete(model="unregistered").status_code == 422
        assert complete().json()["error_code"] == "PROVIDER_AUTHENTICATION_ERROR"
        app.state.providers.pop("openai")
        assert complete().json()["error_code"] == "UNSUPPORTED_PROVIDER"
        monkeypatch.delitem(MODEL_REGISTRY, "gpt-4o-mini")
        assert complete().status_code == 404


def test_startup_never_acquires_async_clients_and_shutdown_closes_all(monkeypatch):
    closes = []

    async def close(adapter):
        closes.append(adapter.provider_name)

    def unexpected_client(adapter):
        pytest.fail(f"Startup acquired the {adapter.provider_name} async client")

    for cls in (OpenAIAdapter, AnthropicAdapter, GeminiAdapter, OllamaAdapter):
        monkeypatch.setattr(cls, "_get_client", unexpected_client)
        monkeypatch.setattr(cls, "aclose", close)
    app = create_app()
    with TestClient(app) as client:
        assert client.get("/v1/models").status_code == 200
        assert not closes
    assert closes == ["ollama", "gemini", "anthropic", "openai"] and app.state.providers == {}


@pytest.mark.asyncio
async def test_gateway_cancellation_propagates_without_persisting_answer(monkeypatch):
    app = create_app()
    entered = asyncio.Event()

    async def complete(request):
        assert request.request_id == current_request.get().request_id
        entered.set()
        await asyncio.Event().wait()

    async with (app.router.lifespan_context(app),
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client):
        monkeypatch.setattr(app.state.providers["openai"], "complete", complete)
        task = asyncio.create_task(client.post("/v1/completions", json={"prompt": "hello"}))
        await asyncio.wait_for(entered.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (await client.get("/v1/stats")).json()["total_requests"] == 0


@pytest.mark.asyncio
async def test_concurrent_gateway_calls_keep_ids_separate_and_do_not_price_cached_usage(monkeypatch):
    app = create_app()
    seen = {}

    async def complete(request):
        await asyncio.sleep(0)
        context = current_request.get()
        assert context is not None
        assert (request.request_id, request.trace_id) == (context.request_id, context.trace_id)
        seen[request.prompt] = (context.request_id, context.trace_id)
        return ProviderResponse(
            provider="openai", model="actual", content="answer", metadata={"outcome": "completed"},
            usage=TokenUsage(input_tokens=5, output_tokens=2, total_tokens=7, total_source="reported",
                             raw_usage={"prompt_tokens_details": {"cached_tokens": 3}}),
        )

    async with (app.router.lifespan_context(app),
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client):
        monkeypatch.setattr(app.state.providers["openai"], "complete", complete)
        prompts = ["hello one", "hello two"]
        responses = await asyncio.gather(*[
            client.post("/v1/completions", json={"prompt": prompt, "system_instruction": "answer simply"})
            for prompt in prompts
        ])
    for prompt, response in zip(prompts, responses):
        assert response.status_code == 200
        body = response.json()
        assert (body["request_id"], body["trace_id"]) == seen[prompt]
        assert body["cost_usd"] is None and body["input_tokens"] == 5
    assert seen[prompts[0]] != seen[prompts[1]]


@pytest.mark.asyncio
async def test_ollama_malformed_body_through_gateway(monkeypatch):
    routing = install_model(monkeypatch, "ollama")
    requests = []

    def respond(req):
        requests.append(req)
        return httpx.Response(200, json={"error": "private upstream body"})

    app = create_app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
        httpx.AsyncClient(transport=httpx.MockTransport(respond)) as local,
    ):
        monkeypatch.setattr(app.state.providers["ollama"], "_get_client", lambda: local)
        assert (await client.put("/v1/routing-config", json=routing)).status_code == 200
        error = await client.post("/v1/completions", json={"prompt": "hello"})
    assert error.status_code == 502
    assert error.json()["error_code"] == "PROVIDER_EXECUTION_ERROR"
    assert "private upstream" not in error.text and len(requests) == 1
