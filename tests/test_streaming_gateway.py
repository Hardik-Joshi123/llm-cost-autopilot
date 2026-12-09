import asyncio
from contextlib import asynccontextmanager
import json
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from llm_cost_router.api import routes
from llm_cost_router.api.app import create_app
from llm_cost_router.core.exceptions import ProviderRateLimitError
from llm_cost_router.core.request_context import current_request
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.models.types import ModelConfig, Tier
from llm_cost_router.providers.interface import ProviderResponseChunk
from llm_cost_router.providers.streaming import close_on_exit
from llm_cost_router.storage.db import get_connection
from test_provider_streaming import EventSource, Wire, sample_events, sdk_client

pytestmark = [pytest.mark.integration, pytest.mark.api]


def sse(text):
    events = []
    for frame in text.split("\n\n"):
        if not frame:
            continue
        event, data = frame.splitlines()
        assert event.startswith("event: ") and data.startswith("data: ")
        events.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def rows():
    with get_connection() as conn:
        return conn.execute("SELECT input_tokens, output_tokens, cost_usd, error FROM request_log ORDER BY id").fetchall()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "ollama"])
async def test_active_route_streams_all_adapters(monkeypatch, provider):
    model = ModelConfig(id="streaming-fixture", provider=provider, provider_model_name="chosen:latest",
                        quality_tier=Tier.TIER_1, max_output_tokens=64,
                        capabilities={"supported": ["completion", "streaming", "max_tokens"]},
                        cost_per_input_token=0.001, cost_per_output_token=0.002)
    monkeypatch.setitem(MODEL_REGISTRY, model.id, model)
    verifier = AsyncMock()
    monkeypatch.setattr("llm_cost_router.api.routes.verify_response", verifier)
    app = create_app()
    wire = Wire(sample_events(provider)) if provider == "ollama" else None
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, stream=wire)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as local,
    ):
        adapter = app.state.providers[provider]
        if provider == "ollama":
            monkeypatch.setattr(adapter, "_get_client", lambda: local)
        else:
            source = EventSource(sample_events(provider))
            upstream, send = sdk_client(provider, source)
            if provider == "gemini":
                @asynccontextmanager
                async def stream_client():
                    yield upstream
                monkeypatch.setattr(adapter, "_stream_client", stream_client)
            else:
                monkeypatch.setattr(adapter, "_get_client", lambda: upstream)
        response = await client.put("/v1/routing-config", json={
            "routing": dict.fromkeys(("tier_1", "tier_2", "tier_3"), model.id),
        })
        assert response.status_code == 200
        assert "streaming" in next(item for item in (await client.get("/v1/models")).json()["models"]
                                   if item["id"] == model.id)["capabilities"]
        supplied = {"x-request-id": uuid4().hex, "x-trace-id": uuid4().hex}
        response = await client.post("/v1/completions", json={"prompt": "hi", "stream": True}, headers=supplied)
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    events = sse(response.text)
    assert [name for name, _ in events] == ["delta", "delta", "final"]
    assert [data["delta"] for _, data in events[:-1]] == [" α\n", "β "]
    assert all(data["provider"] == provider and data["request_id"] == supplied["x-request-id"]
               and data["trace_id"] == supplied["x-trace-id"] and data["model"] == "actual" for _, data in events)
    assert events[-1][1]["outcome"] == "truncated" and events[-1][1]["usage"]["input_tokens"] == 0
    assert "private" not in response.text
    verifier.assert_awaited_once()
    assert verifier.await_args.args[2] == " α\nβ "
    assert len(rows()) == 1 and rows()[0][:2] == (0, 7) and rows()[0][-1] is None
    if provider == "ollama":
        assert len(requests) == 1 and json.loads(requests[0].content)["model"] == "chosen:latest"
        assert wire.source.closed
    else:
        send.assert_awaited_once()
        assert send.await_args.kwargs["model"] == "chosen:latest" and source.closed


def test_stream_requires_effective_capability_and_strict_boolean(monkeypatch):
    app = create_app()
    with TestClient(app) as client:
        stream = AsyncMock()
        monkeypatch.setattr(app.state.providers["gemini"], "stream", stream)
        client.put("/v1/routing-config", json={"routing": dict.fromkeys(
            ("tier_1", "tier_2", "tier_3"), "gemini-3-flash",
        )})
        invalid = client.post("/v1/completions", json={"prompt": "hello", "stream": "true"})
        rejected = client.post("/v1/completions", json={"prompt": "hello", "stream": True})
    assert invalid.status_code == 422 and invalid.json()["errors"][0]["field"] == "stream"
    assert rejected.status_code == 400 and rejected.json()["error_code"] == "UNSUPPORTED_CAPABILITY"
    assert rejected.json()["request_id"] == rejected.headers["x-request-id"]
    stream.assert_not_called()


@pytest.mark.parametrize("mode", ["before_error", "after_error", "unexpected", "incomplete", "blocked", "completed"])
def test_terminal_outcome_error_and_single_persistence(monkeypatch, mode):
    verifier = AsyncMock()
    monkeypatch.setattr("llm_cost_router.api.routes.verify_response", verifier)

    async def stream(request):
        if mode in ("after_error", "unexpected", "incomplete", "completed"):
            yield ProviderResponseChunk(delta="a\nb", index=0)
        if mode in ("before_error", "after_error"):
            raise ProviderRateLimitError("private provider body")
        if mode != "unexpected":
            yield ProviderResponseChunk(terminal=True, outcome=mode, model="actual", index=1)

    app = create_app()
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.providers["openai"], "stream", stream)
        response = client.post("/v1/completions", json={"prompt": "hello", "stream": True})
    events = sse(response.text)
    assert response.status_code == 200 and events[-1][1]["trace_id"] == response.headers["x-trace-id"]
    if mode in ("before_error", "after_error", "unexpected"):
        assert events[-1][0] == "error" and all(name != "final" for name, _ in events)
        assert "private" not in response.text
    else:
        assert events[-1][0] == "final" and events[-1][1]["outcome"] == mode
        assert events[-1][1]["usage"] is None
    result = rows()
    assert len(result) == 1 and result[0][:3] == (None, None, None)
    assert (result[0][-1] is None) == (mode == "completed")
    assert verifier.await_count == int(mode == "completed")


def scope(headers=()):
    return {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": "/v1/completions", "raw_path": b"/v1/completions", "root_path": "",
        "query_string": b"", "headers": [(b"content-type", b"application/json"), *headers],
        "client": ("127.0.0.1", 10000), "server": ("test", 80),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("while_writing", [False, True])
async def test_direct_asgi_incremental_disconnect_and_cleanup(monkeypatch, while_writing):
    app = create_app()
    first = asyncio.Event()
    resume = asyncio.Event()
    disconnected = asyncio.Event()
    cleaned = asyncio.Event()
    first_message = True
    sent = []

    async def receive():
        nonlocal first_message
        if first_message:
            first_message = False
            return {"type": "http.request", "body": b'{"prompt":"hi","stream":true}', "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.body" and message.get("body"):
            first.set()
            if while_writing:
                await asyncio.Event().wait()

    async def clean():
        await asyncio.sleep(0)
        cleaned.set()

    async def stream(request):
        async with close_on_exit(clean):
            assert request.request_id == current_request.get().request_id
            yield ProviderResponseChunk(delta="first")
            await resume.wait()
            pytest.fail("Upstream should have been closed at disconnect")

    async with app.router.lifespan_context(app):
        monkeypatch.setattr(app.state.providers["openai"], "stream", stream)

        async def serve():
            await app(scope(), receive, send)
            assert current_request.get() is None

        job = asyncio.create_task(serve())
        await asyncio.wait_for(first.wait(), 5)
        assert not cleaned.is_set() and not rows()
        assert sse(sent[1]["body"].decode())[0][1]["delta"] == "first"
        disconnected.set()
        await asyncio.wait_for(job, 5)
    assert cleaned.is_set()
    assert len(rows()) == 1 and rows()[0] == (None, None, None, "[OPENAI] STREAM_CANCELLED")
    assert not any(b"event: final" in message.get("body", b"") for message in sent)


def test_failed_stream_persistence_sends_safe_error_without_retry(monkeypatch):
    app = create_app()
    calls = []

    async def stream(request):
        yield ProviderResponseChunk(delta="answer")
        yield ProviderResponseChunk(terminal=True, outcome="completed")

    def fail_write(**fields):
        calls.append(fields)
        raise RuntimeError("private database diagnostics")

    monkeypatch.setattr(routes, "log_request", fail_write)
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.providers["openai"], "stream", stream)
        response = client.post("/v1/completions", json={"prompt": "hi", "stream": True})
    assert response.status_code == 200
    assert [event for event, _ in sse(response.text)] == ["delta", "error"]
    assert "private" not in response.text and len(calls) == 1


@pytest.mark.asyncio
async def test_concurrent_streams_keep_payload_and_correlation_separate(monkeypatch):
    app = create_app()
    seen = {}

    async def stream(request):
        await asyncio.sleep(0)
        context = current_request.get()
        assert context is not None and (request.request_id, request.trace_id) == (context.request_id, context.trace_id)
        seen[request.prompt] = context.request_id
        yield ProviderResponseChunk(delta=request.prompt)
        yield ProviderResponseChunk(terminal=True, outcome="completed")

    async with (app.router.lifespan_context(app),
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client):
        monkeypatch.setattr(app.state.providers["openai"], "stream", stream)
        results = await asyncio.gather(*[
            client.post("/v1/completions", json={"prompt": prompt, "stream": True, "system_instruction": "hello"})
            for prompt in ("one", "two")
        ])
    for prompt, response in zip(("one", "two"), results):
        events = sse(response.text)
        assert events[0][1]["delta"] == prompt
        assert all(data["request_id"] == seen[prompt] for _, data in events)
    assert seen["one"] != seen["two"]
    assert len(rows()) == 2
