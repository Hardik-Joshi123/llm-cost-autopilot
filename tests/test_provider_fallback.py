import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import anthropic
from fastapi.testclient import TestClient
import httpx
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
import pytest

from llm_cost_router.core.exceptions import ProviderTimeoutError
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.database.background_models import FallbackRecord
from llm_cost_router.reliability.fallback import FallbackPolicy
from llm_cost_router.reliability.policy import CircuitPolicy, RetryPolicy
from test_gateway_ledger import setup
from test_ledger_verifier import sdk_message
from test_quality_recovery_gateway import configure
from test_reliability_gateway import BODY, KEY, accounts, enable, sdk_error, set_sdk
from test_streaming_gateway import sse
from llm_cost_router.providers.interface import ProviderResponseChunk

ALTERNATIVE = "claude-sonnet-5"


def install(app, monkeypatch, sdk, *, breaker=False, fail_alternative=False, **overrides):
    runtime = enable(app, retry=RetryPolicy(max_attempts=2, base_seconds=.001, jitter="none", allow_ambiguous_dispatch=True),
                     circuit=CircuitPolicy(enabled=breaker, failure_threshold=1))
    options = {
        "id": "fallback-integration", "candidates": (ALTERNATIVE,), "allow_unknown_context": True,
        "allow_ambiguous_dispatch": True, "unknown_cost": "allow",
        "allowed": ("rate_limited", "unavailable", "circuit_open", "timeout"), "transitions": (("openai", "anthropic"),),
    }
    app.state.fallback_policy = FallbackPolicy(**{**options, **overrides})
    app.state.candidate_credentials = {"openai": True, "anthropic": True}
    set_sdk(monkeypatch, app.state.providers["openai"], sdk)
    timeout = anthropic.APITimeoutError(request=httpx.Request("POST", "https://offline.invalid"))
    alt = AsyncMock(side_effect=timeout if fail_alternative else None,
                    return_value=sdk_message("alternative answer").model_copy(update={"model": ALTERNATIVE}))
    monkeypatch.setattr(app.state.providers["anthropic"], "_get_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=alt)))
    return runtime, alt


def records(ledger):
    with ledger.sessions() as session:
        return list(session.scalars(select(FallbackRecord)))


def test_retry_exhaustion_then_cross_provider_fallback_through_actual_sdk_shapes(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    original = AsyncMock(side_effect=[sdk_error(503), sdk_error(503)])
    with TestClient(app) as client:
        _, alt = install(app, monkeypatch, original)
        response = client.post("/v1/completions", json=BODY)
    assert response.status_code == 200, response.text
    assert response.json()["model_used"] == ALTERNATIVE and response.json()["output"] == "alternative answer"
    parent, rows = accounts(ledger)[0]
    assert original.await_count == 2 and alt.await_count == 1
    assert [row.purpose for row in rows] == ["original", "retry", "fallback"]
    assert rows[2].predecessor_id == rows[1].id and rows[1].predecessor_id == rows[0].id
    assert rows[2].estimate is not None and rows[2].evidence["native_usage"] is not None
    assert records(ledger)[0].attempt_id == rows[2].id and records(ledger)[0].result == "completed"
    assert aggregate_request(ledger, parent.id).total is None
    assert "private" not in str(alt.call_args)


def test_original_circuit_denial_requires_no_fictitious_attempt(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    send = AsyncMock()
    with TestClient(app) as client:
        runtime, alternative = install(app, monkeypatch, send, breaker=True)
        runtime.circuit.record(runtime.circuit.acquire(KEY), "failure")
        result = client.post("/v1/completions", json=BODY)
    assert result.status_code == 200, result.text
    assert send.await_count == 0 and alternative.await_count == 1
    _, rows = accounts(ledger)[0]
    record = records(ledger)[0]
    assert [row.purpose for row in rows] == ["fallback"] and rows[0].predecessor_id is None
    assert record.attempt_id == rows[0].id and record.payload["certainty"] == "not_dispatched"


@pytest.mark.parametrize(("options", "reason"), [
    ({"allow_ambiguous_dispatch": False}, "ambiguous_dispatch_denied"),
    ({"transitions": ()}, "transition_denied"),
    ({"unknown_cost": "deny"}, "incremental_price_unknown"),
    ({"max_attempts": 2}, "combined_limit"),
    ({"candidates": ("gpt-4o-mini",)}, "same_deployment"),
])
def test_fallback_evidence_records_block_and_no_second_provider(monkeypatch, ledger, tmp_path, options, reason):
    app = setup(monkeypatch, ledger, tmp_path)
    with TestClient(app) as client:
        _, alt = install(app, monkeypatch, AsyncMock(side_effect=sdk_error(503)), **options)
        result = client.post("/v1/completions", json=BODY)
    assert result.status_code == 503 and alt.await_count == 0
    decision = records(ledger)[0].payload
    assert decision["reason"] == reason or reason in [candidate["reason"] for candidate in decision["considered"]]


def test_failed_fallback_is_terminal_even_when_multiple_aliases_are_approved(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    with TestClient(app) as client:
        _, alt = install(app, monkeypatch, AsyncMock(side_effect=sdk_error(503)), fail_alternative=True,
                         candidates=(ALTERNATIVE, "gpt-4o"))
        result = client.post("/v1/completions", json=BODY)
    assert result.status_code == 504 and alt.await_count == 1
    assert records(ledger)[0].result == "PROVIDER_TIMEOUT"
    assert len(accounts(ledger)[0][1]) == 3


@pytest.mark.parametrize("case", ["user_error", "b14", "settlement_failure"])
def test_permanent_quality_and_accounting_failures_do_not_enter_fallback(monkeypatch, ledger, tmp_path, case):
    app = setup(monkeypatch, ledger, tmp_path)
    with TestClient(app) as client:
        _, alt = install(app, monkeypatch, AsyncMock(side_effect=sdk_error(400 if case == "user_error" else 503)))
        if case == "b14":
            configure(app, BODY)
        if case == "settlement_failure":
            def fail(*args):
                raise OperationalError(None, None, RuntimeError("PRIVATE"))
            monkeypatch.setattr(app.state.provider_ledger, "finalize", fail)
        response = client.post("/v1/completions", json=BODY)
    assert response.status_code >= 400 and alt.await_count == 0
    assert records(ledger) == [] and "PRIVATE" not in response.text


def test_sse_does_not_switch_after_delta(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    async def stream(request):
        yield ProviderResponseChunk(delta="partial")
        await asyncio.sleep(0)
        raise ProviderTimeoutError("private")
    with TestClient(app) as client:
        _, alt = install(app, monkeypatch, AsyncMock())
        monkeypatch.setattr(app.state.providers["openai"], "stream", stream)
        response = client.post("/v1/completions", json={**BODY, "stream": True})
    assert [kind for kind, _ in sse(response.text)] == ["delta", "error"]
    assert alt.await_count == 0 and records(ledger) == []
