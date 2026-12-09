import asyncio
import logging
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI, Request

from llm_cost_router.api.app import create_app
from llm_cost_router.core.request_context import current_request
from llm_cost_router.observability.logging import SensitiveDataFilter
from llm_cost_router.providers.interface import ProviderRequest
from llm_cost_router.providers.normalization import normalize_response


@pytest.fixture
def app():
    app = create_app()

    @app.get("/request-context-probe")
    async def probe(request: Request):
        context = request.state.request_context
        await asyncio.sleep(0)
        assert current_request.get() is context
        record = logging.makeLogRecord({"msg": "probe", "context": {"request_id": "forged", "trace_id": "forged"}})
        SensitiveDataFilter().filter(record)
        provider_request = ProviderRequest(model="test", prompt="test", **record.__dict__["context"])
        result = normalize_response(provider="openai", request=provider_request, model=None, content="ok",
                                    finish_reason="stop", usage=None, latency_ms=0, raw_response=None)
        return {"request_id": result.request_id, "trace_id": result.trace_id}

    @app.get("/request-context-error")
    async def fail():
        raise RuntimeError("private exception and credentials")

    return app


@pytest.mark.asyncio
async def test_concurrent_correlation_and_cleanup(app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        ids = [(uuid4().hex, uuid4().hex) for _ in range(8)]
        responses = await asyncio.gather(*[
            client.get("/request-context-probe", headers={"x-request-id": request_id, "x-trace-id": trace_id})
            for request_id, trace_id in ids
        ])
        for response, (request_id, trace_id) in zip(responses, ids):
            assert response.json() == {"request_id": request_id, "trace_id": trace_id}
            assert response.headers["x-request-id"] == request_id
            assert response.headers["x-trace-id"] == trace_id
        generated = [(await client.get("/request-context-probe")).json() for _ in range(2)]
        assert len({UUID(value) for result in generated for value in result.values()}) == 4
    assert current_request.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["x" * 100, "Bearer secret", "0" * 32])
async def test_invalid_and_duplicate_ids_replaced_in_problem_details(app, bad):
    valid = uuid4().hex
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/completions", json={}, headers=[
            ("x-request-id", bad), ("x-trace-id", valid), ("x-trace-id", valid),
        ])
    assert response.status_code == 422
    assert response.headers["content-type"] == "application/problem+json"
    for field, submitted in (("request_id", bad), ("trace_id", valid)):
        value = response.json()[field]
        assert value != submitted and UUID(value).version == 4
        assert value == response.headers["x-" + field.replace("_", "-")]


@pytest.mark.asyncio
async def test_unexpected_error_and_cancellation_clean_up(app: FastAPI):
    entered = asyncio.Event()

    @app.get("/request-context-cancel")
    async def cancel():
        assert current_request.get() is not None
        entered.set()
        await asyncio.Event().wait()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        failed = await client.get("/request-context-error")
        assert failed.status_code == 500
        assert failed.json()["trace_id"] == failed.headers["x-trace-id"]
        assert "private exception" not in failed.text
        assert current_request.get() is None

        async def pending():
            try:
                await client.get("/request-context-cancel")
            finally:
                assert current_request.get() is None

        task = asyncio.create_task(pending())
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
