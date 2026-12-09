import asyncio
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import httpx
import openai
import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from llm_cost_router.core.exceptions import ProviderTimeoutError
from llm_cost_router import settings
from llm_cost_router.cost import execution as engine
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.database.ledger_models import AccountingRequest
from llm_cost_router.database.quality_audit import append_quality, load_quality
from llm_cost_router.providers.interface import ProviderResponseChunk
from llm_cost_router.reliability.policy import CircuitPolicy, ReliabilityPolicy, RetryPolicy
from llm_cost_router.reliability.runtime import Reliability
from test_gateway_ledger import FOREGROUND, foreground, setup
from test_quality_recovery_gateway import BODY as RECOVERY_BODY, configure
from test_reliability import Clock
from test_streaming_gateway import sse

pytestmark = pytest.mark.integration
BODY = {"prompt": "hello", "system_instruction": "text"}
KEY = ("openai", FOREGROUND)


def enable(app, *, retry=None, circuit=None, clock=None, **limits):
    cfg = ReliabilityPolicy(
        id="b15-test", retry=retry or RetryPolicy(max_attempts=2, base_seconds=.002, jitter="none"),
        circuit=circuit or CircuitPolicy(), **limits,
    )
    app.state.reliability = Reliability(cfg, clock=clock or ClockMonotonic(), origin="synthetic_fixture")
    return app.state.reliability


class ClockMonotonic:
    def __call__(self):
        from time import monotonic
        return monotonic()


def accounts(ledger):
    with ledger.sessions() as session:
        ids = tuple(session.scalars(select(AccountingRequest.id).order_by(AccountingRequest.created_at)))
    return [ledger.snapshot(parent) for parent in ids]


def sdk_error(code, headers=None):
    request = httpx.Request("POST", "https://offline.invalid")
    response = httpx.Response(code, request=request, headers=headers)
    error = {429: openai.RateLimitError, 401: openai.AuthenticationError,
             400: openai.BadRequestError, 503: openai.InternalServerError}[code]
    return error("private upstream response", response=response, body={"private": True})


def set_sdk(monkeypatch, provider, send):
    monkeypatch.setattr(provider, "_get_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=send),
    )))


@pytest.mark.parametrize(("code", "expected"), [(429, 200), (401, 502), (400, 502), (503, 503)])
def test_gateway_classifies_sdk_response_and_prices_separate_attempts(monkeypatch, ledger, tmp_path, code, expected):
    from llm_cost_router.benchmarking.fixtures import Probe, _openai, invocation
    from llm_cost_router.benchmarking.metrics import Case
    from llm_cost_router.api.schemas import CompletionRequest

    app = setup(monkeypatch, ledger, tmp_path)
    calls = []

    async def send(**kw):
        calls.append(kw)
        if len(calls) == 1:
            raise sdk_error(code, {"Retry-After": "0"})
        fixture = Case(id="retry", task="question_answering", request=CompletionRequest.model_validate(BODY), answer="second")
        token = invocation.set(Probe(fixture))
        try:
            return await _openai(**kw)
        finally:
            invocation.reset(token)

    with TestClient(app) as client:
        runtime = enable(app)
        set_sdk(monkeypatch, app.state.providers["openai"], send)
        response = client.post("/v1/completions", json=BODY)
    assert response.status_code == expected and "private" not in response.text.lower()
    parent, attempts = accounts(ledger)[0]
    assert len(calls) == len(attempts) == (2 if expected == 200 else 1)
    assert parent.foreground_closed
    if expected == 200:
        first, retry = attempts
        assert first.id != retry.id and retry.predecessor_id == first.id
        assert [first.purpose, retry.purpose] == ["original", "retry"]
        assert calls[0]["model"] == calls[1]["model"] == FOREGROUND
        assert first.evidence["total"] is None and retry.evidence["total"] is not None
        total = aggregate_request(ledger, parent.id)
        assert total.total is None and total.known_subtotal == Decimal(retry.evidence["total"])
        assert response.json()["output"] == "second"
        health = runtime.snapshot(KEY, adapter=True, credential=True)
        assert health.status == "healthy" and health.successes == 1 and health.failures == 0


def test_deadline_timeout_can_retry_only_with_explicit_ambiguous_permission(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    retry = RetryPolicy(max_attempts=2, allowed=("timeout",), allow_ambiguous_dispatch=True, base_seconds=.001, jitter="none")
    calls = []

    async def send(request):
        calls.append(request)
        if len(calls) == 1:
            await asyncio.Future()
        return foreground()

    with TestClient(app) as client:
        enable(app, retry=retry, foreground_seconds=3, attempt_seconds=.035)
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        response = client.post("/v1/completions", json=BODY)
    assert response.status_code == 200 and len(calls) == 2
    parent, attempts = accounts(ledger)[0]
    assert attempts[0].status == "timeout" and attempts[0].evidence["timeout_boundary"] == "attempt"
    assert 0 < attempts[0].evidence["execution_cap_seconds"] <= .035
    assert attempts[0].evidence["native_usage"] is None and aggregate_request(ledger, parent.id).total is None


def test_retry_after_over_cap_and_circuit_admission_never_create_retry_rows(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    sdk = AsyncMock(side_effect=[sdk_error(429, {"Retry-After": "900"}), sdk_error(503)])
    with TestClient(app) as client:
        enable(app, circuit=CircuitPolicy(enabled=True, failure_threshold=1, cooldown_seconds=20),
               retry=RetryPolicy(max_attempts=2, allow_ambiguous_dispatch=True))
        set_sdk(monkeypatch, app.state.providers["openai"], sdk)
        limited, unavailable, blocked = [client.post("/v1/completions", json=BODY) for _ in range(3)]
    assert [r.status_code for r in (limited, unavailable, blocked)] == [429, 503, 503]
    assert blocked.json()["error_code"] == "PROVIDER_CIRCUIT_OPEN"
    assert sdk.await_count == 2
    assert [len(attempts) for _, attempts in accounts(ledger)] == [1, 1, 0]
    assert all(parent.foreground_closed for parent, _ in accounts(ledger))


@pytest.mark.parametrize("before_dispatch", [True, False])
def test_ledger_failure_never_repeats_or_dispatches_without_intent(monkeypatch, ledger, tmp_path, before_dispatch):
    app = setup(monkeypatch, ledger, tmp_path)
    send = AsyncMock(side_effect=ProviderTimeoutError("private"))
    def fail(*args, **kwargs):
        raise OperationalError(None, None, RuntimeError("PRIVATE"))
    with TestClient(app) as client:
        enable(app, retry=RetryPolicy(max_attempts=2, allowed=("timeout",), allow_ambiguous_dispatch=True))
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        monkeypatch.setattr(app.state.provider_ledger, "prepare_attempt" if before_dispatch else "finalize", fail)
        result = client.post("/v1/completions", json=BODY)
    assert result.status_code == 503 and result.json()["error_code"] == "ACCOUNTING_UNAVAILABLE"
    assert "PRIVATE" not in result.text
    assert send.await_count == (0 if before_dispatch else 1)
    parent, attempts = accounts(ledger)[0]
    assert parent.foreground_closed and [r.status for r in attempts] == ([] if before_dispatch else ["dispatched"])


@pytest.mark.parametrize(("boundary", "delay_first"), [("stream_first", True), ("stream_idle", False), ("stream_total", False)])
def test_sse_limits_preserve_partial_evidence_without_restart(monkeypatch, ledger, tmp_path, boundary, delay_first):
    app = setup(monkeypatch, ledger, tmp_path)
    offered = []
    closed = []

    async def stream(request):
        offered.append(request)
        try:
            if not delay_first:
                yield ProviderResponseChunk(delta="partial")
            await asyncio.Future()
            yield ProviderResponseChunk(terminal=True)
        finally:
            closed.append(True)

    with TestClient(app) as client:
        enable(app, first_content_seconds=.028, stream_idle_seconds=.028 if boundary != "stream_total" else 1,
               stream_total_seconds=.065 if boundary == "stream_total" else 1)
        monkeypatch.setattr(app.state.providers["openai"], "stream", stream)
        response = client.post("/v1/completions", json={**BODY, "stream": True})
    messages = sse(response.text)
    assert [name for name, _ in messages] == (["error"] if delay_first else ["delta", "error"])
    assert messages[-1][1]["error_code"] in ("EXECUTION_DEADLINE_EXCEEDED", "PROVIDER_TIMEOUT")
    assert len(offered) == len(closed) == 1
    parent, attempts = accounts(ledger)[0]
    assert len(attempts) == 1 and attempts[0].status == "timeout"
    assert attempts[0].evidence["timeout_boundary"] == boundary
    assert attempts[0].evidence["native_usage"] is None and parent.foreground_closed


@pytest.mark.asyncio
async def test_cancellation_during_backoff_closes_request_without_new_attempt(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    sleeping = asyncio.Event()
    original = engine.retry_step

    def observer(*args, **kwargs):
        result = original(*args, **kwargs)
        sleeping.set()
        return result

    send = AsyncMock(side_effect=ProviderTimeoutError("private"))
    async with app.router.lifespan_context(app):
        enable(app, retry=RetryPolicy(max_attempts=2, allowed=("timeout",), allow_ambiguous_dispatch=True,
                                     base_seconds=2, jitter="none"))
        monkeypatch.setattr(engine, "retry_step", observer)
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            task = asyncio.create_task(client.post("/v1/completions", json=BODY))
            await asyncio.wait_for(sleeping.wait(), 4)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    parent, attempts = accounts(ledger)[0]
    assert parent.foreground_closed
    assert len(attempts) == send.await_count == 1


def test_retry_answer_owns_background_evaluation_and_uses_fresh_deadline(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    reference_calls = []

    async def stall(request):
        reference_calls.append(request)
        await asyncio.Future()

    with TestClient(app) as client:
        enable(app, verification_seconds=.09, retry=RetryPolicy(
            max_attempts=2, allowed=("timeout",), allow_ambiguous_dispatch=True, base_seconds=.001, jitter="none",
        ))
        monkeypatch.setattr(app.state.providers["openai"], "complete",
                            AsyncMock(side_effect=[ProviderTimeoutError("private"), foreground()]))
        monkeypatch.setattr(app.state.providers["anthropic"], "complete", stall)
        response = client.post("/v1/completions", json={"prompt": "hello"})
    assert response.status_code == 200 and len(reference_calls) == 1
    parent, calls = accounts(ledger)[0]
    assert [r.purpose for r in calls] == ["original", "retry", "reference"]
    assert calls[2].predecessor_id == calls[1].id and parent.verification == "failed"
    assert calls[2].evidence["timeout_boundary"] == "verification"


def test_b14_exhaustion_after_authorization_cannot_dispatch_alternative(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    clock = Clock()

    def audit(sessions, request, attempt, slot, evidence):
        result = append_quality(sessions, request, attempt, slot, evidence)
        if slot == "authorization":
            clock.value += 3
        return result

    send = AsyncMock(return_value=foreground().model_copy(update={"content": "8"}))
    with TestClient(app) as client:
        configure(app)
        enable(app, clock=clock, recovery_seconds=1.0)
        monkeypatch.setattr("llm_cost_router.verification.recovery.append_quality", audit)
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        response = client.post("/v1/completions", json=RECOVERY_BODY)
    parent, attempts = accounts(ledger)[0]
    slots = {row.slot: row.payload for row in load_quality(ledger.sessions, parent.id)}
    assert response.status_code == 504 and len(attempts) == send.await_count == 1
    assert slots["escalation"]["reason"] == "escalation_deadline_expired"
    assert "selection" not in slots and parent.verification == "failed"


def test_startup_reads_operator_policy_and_checks_strict_accounting(monkeypatch, ledger, tmp_path):
    from llm_cost_router.core.exceptions import ConfigurationError

    app = setup(monkeypatch, ledger, tmp_path)
    policy_file = tmp_path / "reliability.json"
    policy_file.write_text('{"id":"offline-startup","attempt_seconds":2}', encoding="utf8")
    configured = settings.get_settings().model_copy(update={
        "reliability_mode": "enforce", "reliability_policy_file": policy_file,
    })
    monkeypatch.setattr(settings, "get_settings", lambda: configured)
    with TestClient(app):
        assert app.state.reliability.policy.id == "offline-startup"
    monkeypatch.setattr(settings, "PROVIDER_LEDGER_ENABLED", False)
    with pytest.raises(ConfigurationError), TestClient(app):
        pass


def test_foreground_expiry_during_preparation_does_not_invoke_provider(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    clock = Clock()
    complete = AsyncMock()
    with TestClient(app) as client:
        enable(app, clock=clock, foreground_seconds=1)
        authority = app.state.provider_ledger
        original = authority.prepare_attempt
        def prepare(*args, **kwargs):
            identity = original(*args, **kwargs)
            clock.value += 2
            return identity
        monkeypatch.setattr(authority, "prepare_attempt", prepare)
        monkeypatch.setattr(app.state.providers["openai"], "complete", complete)
        response = client.post("/v1/completions", json=BODY)
    assert response.status_code == 504 and complete.await_count == 0
    parent, attempts = accounts(ledger)[0]
    assert parent.foreground_closed and attempts[0].dispatched_at is None and attempts[0].status == "not_dispatched"


def test_stream_success_observes_once_and_preserves_terminal_usage(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    async def stream(_):
        yield ProviderResponseChunk(delta="one")
        yield ProviderResponseChunk(delta="two")
        yield ProviderResponseChunk(terminal=True, outcome="completed", provider="openai", reported_model=FOREGROUND,
                                    model=FOREGROUND, usage=foreground().usage)
    with TestClient(app) as client:
        runtime = enable(app)
        monkeypatch.setattr(app.state.providers["openai"], "stream", stream)
        response = client.post("/v1/completions", json={**BODY, "stream": True})
    packets = sse(response.text)
    assert [kind for kind, _ in packets] == ["delta", "delta", "final"]
    assert packets[-1][1]["usage"]["input_tokens"] == foreground().usage.input_tokens
    state = runtime.snapshot(KEY, adapter=True, credential=True)
    assert state.successes == 1 and state.latest and state.latest.reported_model == FOREGROUND
