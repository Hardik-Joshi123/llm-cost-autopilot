import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.exc import OperationalError

from llm_cost_router import settings
from llm_cost_router.api import app as app_module
from llm_cost_router.api.app import create_app
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.providers.interface import ProviderResponseChunk
from llm_cost_router.storage.db import get_connection
from test_accounted_execution import reply
from test_cost_calculation import config
from test_gateway_cost_integration import write_pricing
from test_ledger_verifier import NATIVE, PRICING, sdk_message
from test_streaming_gateway import rows, scope, sse

pytestmark = pytest.mark.integration
FOREGROUND = "gpt-4o-mini"
FIRST = datetime(2025, 1, 1, tzinfo=UTC)


def setup(monkeypatch, ledger, tmp_path):
    monkeypatch.setattr(settings, "PROVIDER_LEDGER_ENABLED", True)
    monkeypatch.setattr(app_module, "get_session_factory", lambda: ledger.sessions)
    write_pricing(monkeypatch, tmp_path, model=FOREGROUND, records=(
        config(model=FOREGROUND, effective_from=FIRST, application_approved_at=FIRST),
    ))
    return create_app()


def foreground():
    return reply(model=FOREGROUND)


def test_json_cost_uses_one_durable_foreground_and_keeps_legacy_separate(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    provider = AsyncMock(return_value=foreground())
    identifiers = {"x-request-id": uuid4().hex, "x-trace-id": uuid4().hex}
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.providers["openai"], "complete", provider)
        original = client.post("/v1/completions", json={"prompt": "hello", "system_instruction": "text"}, headers=identifiers)
        other = client.post("/v1/completions", json={"prompt": "hello", "system_instruction": "text"}, headers=identifiers)
        app.state.pricing_registry = type(app.state.pricing_registry)(records=())
        assert client.get("/v1/accounting").status_code == 404
    assert original.status_code == other.status_code == 200
    assert provider.await_count == 2
    assert original.json()["cost_usd"] is not None
    a, b = [response.json()["financial"]["request_accounting"] for response in (original, other)]
    assert a["accounting_id"] != b["accounting_id"] and a["request_id"] == b["request_id"] == identifiers["x-request-id"]
    assert a["trace_id"] == b["trace_id"] == identifiers["x-trace-id"]
    for result in (a, b):
        assert result["status"] == "complete" and result["counts"]["recorded"] == 1
        assert Decimal(result["total"]) == Decimal("0.006")
        header, calls = ledger.snapshot(UUID(result["accounting_id"]))
        assert calls[0].purpose == "original" and calls[0].estimate["price"]["id"] == "first"
        assert calls[0].estimate["currency"] == "USD"
        assert header.legacy_row_id is not None and calls[0].evidence["price"]["id"] == "first"
        assert Decimal(calls[0].evidence["price"]["rates"]["standard_input"]) == Decimal("2")
        assert Decimal(calls[0].evidence["total"]) == Decimal("0.006")
        assert aggregate_request(ledger, header.id).total == Decimal("0.006")
    assert len(rows()) == 2


@pytest.mark.parametrize("stream", [False, True])
def test_gateway_returns_pending_then_verifier_finishes_durably(monkeypatch, ledger, tmp_path, stream):
    app = setup(monkeypatch, ledger, tmp_path)

    async def emit(request):
        yield ProviderResponseChunk(delta="answer", index=0)
        yield ProviderResponseChunk(
            provider="openai", model=FOREGROUND, reported_model=FOREGROUND, provider_response_id="stream-id",
            index=1, terminal=True, outcome="completed", usage=foreground().usage,
        )

    sdk = AsyncMock(side_effect=[sdk_message("reference"), sdk_message("5")])
    with TestClient(app) as client:
        app.state.pricing_config = PRICING.model_copy(update={"executions": (
            *PRICING.executions, *app.state.pricing_config.executions,
        )})
        registry = app.state.pricing_registry
        app.state.pricing_registry = type(registry)(records=(
            *registry.records,
            config("anthropic", NATIVE, id="judge-price", effective_from=FIRST),
        ))
        monkeypatch.setattr(app.state.providers["anthropic"], "_get_client",
                            lambda: SimpleNamespace(messages=SimpleNamespace(create=sdk)))
        monkeypatch.setattr(app.state.providers["openai"], "stream", emit)
        monkeypatch.setattr(app.state.providers["openai"], "complete", AsyncMock(return_value=foreground()))
        response = client.post("/v1/completions", json={"prompt": "hello", "stream": stream})
    assert response.status_code == 200
    packet = sse(response.text)[-1][1] if stream else response.json()
    pending = packet["financial"]["request_accounting"]
    assert pending["verification"] == "scheduled" and pending["status"] == "pending_verification"
    assert pending["counts"]["recorded"] == 1 and pending["total"] is None
    identity = UUID(pending["accounting_id"])
    header, calls = ledger.snapshot(identity)
    final = aggregate_request(ledger, identity)
    assert sdk.await_count == 2 and [call.purpose for call in calls] == ["original", "reference", "judge"]
    assert final.status == "complete" and final.verification == "completed" and final.total is not None
    assert final.generation_subtotal == Decimal("0.006") and final.verification_subtotal == Decimal("0.000104")
    assert final.total == Decimal("0.006104")
    if stream:
        assert calls[0].evidence["provider_response_id"] == "stream-id"
    with get_connection() as db:
        assert db.execute("SELECT quality_score FROM request_log WHERE id=?", (header.legacy_row_id,)).fetchone() == (5.0,)


@pytest.mark.parametrize("stream", [False, True])
def test_strict_failure_before_intent_prevents_any_dispatch(monkeypatch, ledger, tmp_path, stream):
    app = setup(monkeypatch, ledger, tmp_path)

    def unavailable(*args, **kwargs):
        raise OperationalError(None, None, RuntimeError("PRIVATE DB password"))

    provider = AsyncMock()
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.provider_ledger, "prepare_attempt", unavailable)
        monkeypatch.setattr(app.state.providers["openai"], "complete", provider)
        monkeypatch.setattr(app.state.providers["openai"], "stream", provider)
        result = client.post("/v1/completions", json={"prompt": "hello", "stream": stream})
    assert result.status_code == 503 and result.json()["error_code"] == "ACCOUNTING_UNAVAILABLE"
    assert "PRIVATE" not in result.text
    provider.assert_not_called()


def test_after_dispatch_finalization_failure_is_visible_without_second_generation(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)

    def unavailable(*args, **kwargs):
        raise OperationalError(None, None, RuntimeError("PRIVATE DB password"))

    provider = AsyncMock(return_value=foreground())
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.provider_ledger, "finalize", unavailable)
        monkeypatch.setattr(app.state.providers["openai"], "complete", provider)
        result = client.post("/v1/completions", json={"prompt": "hello"})
    assert result.status_code == 200
    audit = result.json()["financial"]["request_accounting"]
    assert audit["status"] == "unavailable" and audit["total"] is None
    assert result.json()["financial"]["foreground_token_cost"]["status"] == "calculated"
    header, calls = ledger.snapshot(UUID(audit["accounting_id"]))
    assert header.verification == "not_required" and calls[0].status == "dispatched"
    assert aggregate_request(ledger, header.id).status == "indeterminate"
    provider.assert_awaited_once()


@pytest.mark.asyncio
async def test_direct_asgi_disconnect_closes_stream_and_records_unknown_once(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    recorded_ids = []
    first = asyncio.Event()
    receive_count = 0
    closed = False
    sent = []

    async def receive():
        nonlocal receive_count
        receive_count += 1
        if receive_count == 1:
            return {"type": "http.request", "body": b'{"prompt":"hi","stream":true}', "more_body": False}
        await first.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if b"event: delta" in message.get("body", b""):
            first.set()
            await asyncio.Event().wait()

    async def stream(request):
        nonlocal closed
        try:
            yield ProviderResponseChunk(delta="partial")
            await asyncio.Event().wait()
        finally:
            closed = True

    async with app.router.lifespan_context(app):
        def create(request_id, trace_id):
            identity = ledger.create_request(request_id, trace_id)
            recorded_ids.append(identity)
            return identity

        monkeypatch.setattr(app.state.provider_ledger, "create_request", create)
        monkeypatch.setattr(app.state.providers["openai"], "stream", stream)
        await asyncio.wait_for(app(scope(), receive, send), timeout=5)
    assert closed and len(recorded_ids) == 1
    _, attempts = ledger.snapshot(recorded_ids[0])
    assert len(attempts) == 1 and attempts[0].status == "cancelled" and attempts[0].evidence["total"] is None
    assert len(rows()) == 1 and rows()[0][-1] == "[OPENAI] STREAM_CANCELLED"
    assert all(b"event: final" not in message.get("body", b"") for message in sent)
