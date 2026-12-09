import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock
from uuid import UUID

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy.exc import OperationalError

from llm_cost_router import settings
from llm_cost_router.benchmarking.runner import _fixtures_for
from llm_cost_router.cost.budget import Budgets
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.core.exceptions import ConfigurationError
from llm_cost_router.evaluation.judge import JudgeEnvironment
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.providers.interface import ProviderResponseChunk
from llm_cost_router.verification.selective import SelectiveVerification
from llm_cost_router.workers.payload import PayloadCipher
from llm_cost_router.workers.publisher import Publisher
from llm_cost_router.workers.repository import Jobs
from llm_cost_router.workers.runtime import execute
from llm_cost_router.workers.scheduling import Scheduling
from test_durable_jobs import config
from test_gateway_ledger import foreground, setup
from test_provider_fallback import ALTERNATIVE, install
from test_quality_recovery_gateway import BODY as QUALITY_BODY, configure, fake
from test_reliability_gateway import BODY, KEY, accounts, enable, set_sdk, sdk_error
from test_request_idempotency import authority, headers
from test_selective_verification import mock_adapter, override, policy
from test_streaming_gateway import scope, sse

MODELS = {"gpt-4o-mini", "gpt-4o", ALTERNATIVE}


def application(monkeypatch, ledger, tmp_path, capacity="100"):
    app = setup(monkeypatch, ledger, tmp_path)
    now = datetime.now(UTC)
    repo = Budgets(ledger.sessions, "deployed")
    repo.create(policy="offline-prices")
    period = repo.add_period(now - timedelta(hours=1), now + timedelta(hours=1), Decimal(capacity))
    cfg = settings.get_settings().model_copy(update={
        "provider_ledger_enabled": True, "budget_mode": "guarded", "budget_scope": repo.scope,
    })
    monkeypatch.setattr(settings, "get_settings", lambda: cfg)
    return app, repo, period


def priced(app):
    terms = _fixtures_for(MODELS)
    app.state.pricing_config = terms
    app.state.pricing_registry = terms.build_registry()


@pytest.mark.parametrize("case", ["success", "no_capacity", "unknown_usage", "no_price", "storage_failure"])
def test_active_json_financial_authority(monkeypatch, ledger, tmp_path, case):
    app, repo, period = application(monkeypatch, ledger, tmp_path, "0" if case == "no_capacity" else "100")
    result = foreground()
    send = AsyncMock(return_value=result.model_copy(update={"usage": None}) if case == "unknown_usage" else result)
    with TestClient(app) as client:
        runtime = enable(app)
        assert app.state.provider_ledger.budgets.scope == "deployed"
        authority(app, app.state.provider_ledger)
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        if case == "storage_failure":
            def deny(*_, **_kwargs):
                raise OperationalError(None, None, RuntimeError("Simulated private database secret"))
            monkeypatch.setattr(app.state.provider_ledger.budgets, "reserve", deny)
            monkeypatch.setattr(app.state.provider_ledger, "close_foreground", deny)
        if case == "no_price":
            app.state.pricing_registry = type(app.state.pricing_registry)(records=())
        first = client.post("/v1/completions", json=BODY, headers={**headers(), "x-budget-scope": "untrusted"})
        if case in ("success", "unknown_usage"):
            replay = client.post("/v1/completions", json=BODY, headers=headers())
            assert replay.json() == first.json() and replay.headers["Idempotency-Replayed"] == "true"
    balance, rows = repo.inspect(period)
    if case in ("success", "unknown_usage"):
        assert first.status_code == 200 and send.await_count == len(rows) == 1
        assert rows[0].state == ("settled" if case == "success" else "unresolved")
        assert (balance.spent > 0) == (case == "success")
        assert (balance.exposed > 0) == (case == "unknown_usage")
    else:
        assert first.status_code == 503 and send.await_count == len(rows) == 0
        assert first.json()["error_code"] == ("ACCOUNTING_UNAVAILABLE" if case == "storage_failure"
                                               else "BUDGET_AUTHORIZATION_UNAVAILABLE")
        assert "private" not in first.text.lower() and "deployed" not in first.text
        assert runtime.snapshot(KEY, adapter=True, credential=True).failures == 0
    assert repo.verify_balance(period)


def test_invalid_guarded_mode_requires_strict_accounting(monkeypatch, ledger, tmp_path):
    app, _, _ = application(monkeypatch, ledger, tmp_path)
    monkeypatch.setattr(settings, "PROVIDER_LEDGER_ENABLED", False)
    with pytest.raises(ConfigurationError, match="strict accounting"), TestClient(app):
        pass


@pytest.mark.parametrize("case", ["retry", "retry_denied", "fallback", "fallback_denied"])
def test_reliability_operations_need_separate_budget_authority(monkeypatch, ledger, tmp_path, case):
    from llm_cost_router.benchmarking.fixtures import Probe, _openai, invocation
    from llm_cost_router.benchmarking.metrics import Case
    from llm_cost_router.api.schemas import CompletionRequest

    app, repo, period = application(monkeypatch, ledger, tmp_path)
    calls = []

    async def original(**kwargs):
        calls.append("original_provider")
        if case == "fallback_denied" and len(calls) == 2 or case == "retry_denied" and len(calls) == 1:
            repo.revise(period, capacity=repo.inspect(period)[0].held, revision=1)
        if len(calls) == 1 or case.startswith("fallback"):
            raise sdk_error(503 if case.startswith("fallback") else 429, {"Retry-After": "0"})
        fixture = Case(id="budget-retry", task="question_answering",
                       request=CompletionRequest.model_validate(BODY), answer="second")
        context = invocation.set(Probe(fixture))
        try:
            return await _openai(**kwargs)
        finally:
            invocation.reset(context)

    with TestClient(app) as client:
        priced(app)
        if case.startswith("fallback"):
            _, alternative = install(app, monkeypatch, original)
        else:
            enable(app)
            alternative = AsyncMock()
            set_sdk(monkeypatch, app.state.providers["openai"], original)
        result = client.post("/v1/completions", json=BODY)
    expected = {
        "retry": (200, ["original", "retry"], 2, 0),
        "retry_denied": (503, ["original"], 1, 0),
        "fallback": (200, ["original", "retry", "fallback"], 2, 1),
        "fallback_denied": (503, ["original", "retry"], 2, 0),
    }[case]
    parent, attempts = accounts(ledger)[0]
    assert (result.status_code, [a.purpose for a in attempts], len(calls), alternative.await_count) == expected
    balance, rows = repo.inspect(period)
    assert len(rows) == expected[2] + expected[3]
    assert len({r.attempt_id for r in rows}) == len(rows) and all(r.request_id == parent.id for r in rows)
    assert balance.exposed > 0 and repo.verify_balance(period)
    if case.endswith("denied"):
        assert result.json()["error_code"] == "BUDGET_AUTHORIZATION_UNAVAILABLE"


@pytest.mark.parametrize("required_denial", [False, True])
def test_quality_replacement_honors_reservation_and_mandatory_delivery(monkeypatch, ledger, tmp_path, required_denial):
    app, repo, period = application(monkeypatch, ledger, tmp_path)
    with TestClient(app) as client:
        priced(app)
        configure(app, **({"required": True, "failure": "withhold", "stream": "reject"} if required_denial else {}))
        calls = fake(app, monkeypatch, "8", "9")
        complete = app.state.providers["openai"].complete

        async def generate(request):
            if required_denial:
                repo.revise(period, capacity=Decimal(0), revision=1)
            return await complete(request)
        monkeypatch.setattr(app.state.providers["openai"], "complete", generate)
        result = client.post("/v1/completions", json=QUALITY_BODY)
    _, rows = accounts(ledger)[0]
    assert calls == (["original"] if required_denial else ["original", "alternative"])
    assert [r.purpose for r in rows] == (["original"] if required_denial else ["original", "escalation"])
    if required_denial:
        assert result.status_code == 502
    else:
        assert result.status_code == 200 and result.json()["output"] == "9"
    assert len(repo.inspect(period)[1]) == len(rows) and repo.verify_balance(period)


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [False, True])
async def test_sse_terminal_usage_or_partial_exposure(monkeypatch, ledger, tmp_path, interrupt):
    app, repo, period = application(monkeypatch, ledger, tmp_path)
    messages, calls = [], []
    first = asyncio.Event()
    read = False

    async def receive():
        nonlocal read
        if not read:
            read = True
            return {"type": "http.request", "body": b'{"prompt":"text","system_instruction":"text","stream":true}'}
        await first.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)
        if interrupt and b"event: delta" in message.get("body", b""):
            first.set()

    async def stream(request):
        calls.append(request.model)
        yield ProviderResponseChunk(delta="text")
        if interrupt:
            await asyncio.Future()
        yield ProviderResponseChunk(
            provider="openai", model=request.model, reported_model=request.model, terminal=True,
            outcome="completed", usage=foreground().usage,
        )

    async with app.router.lifespan_context(app):
        monkeypatch.setattr(app.state.providers["openai"], "stream", stream)
        await asyncio.wait_for(app(scope(), receive, send), 10)
    events = [kind for message in messages if message.get("body") for kind, _ in sse(message["body"].decode())]
    assert events == (["delta"] if interrupt else ["delta", "final"])
    balance, (row,) = repo.inspect(period)
    assert len(calls) == 1 and row.state == ("unresolved" if interrupt else "settled")
    assert (balance.exposed > 0) == interrupt and repo.verify_balance(period)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["normal", "mismatch", "checkpoint"])
async def test_duplicate_worker_delivery_gets_no_duplicate_financial_authority(monkeypatch, ledger, tmp_path, case):
    app, repo, period = application(monkeypatch, ledger, tmp_path)
    cfg = config()
    sent = []
    selected = policy(reference=True)
    async with app.router.lifespan_context(app):
        runtime = enable(app)
        override(app, selected)
        priced(app)
        calls = mock_adapter(app, monkeypatch)
        now = [datetime.now(UTC)]
        jobs = Jobs(app.state.provider_ledger, clock=lambda: now[0], guarded=True)
        app.state.durable_verification = Scheduling(Publisher(jobs, sent.append), PayloadCipher(cfg.background_payload_key), 90, 5)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            response = await client.post("/v1/completions", json={"prompt": "A private case with a descriptive answer."})
        assert response.status_code == 200 and len(sent) == 1
        assert len(repo.inspect(period)[1]) == 1
        env = JudgeEnvironment(MODEL_REGISTRY, app.state.providers, app.state.candidate_credentials,
                               app.state.pricing_config, app.state.pricing_registry)

        @asynccontextmanager
        async def worker(_):
            yield SelectiveVerification("selective", selected, env, origin="synthetic_fixture"), runtime

        if case == "mismatch":
            jobs = Jobs(ProviderCallLedger(ledger.sessions), guarded=True)
        if case == "checkpoint":
            def store_only(claim, *, reason, result=None):
                assert jobs.checkpoint(claim, reason, result)
                return False
            monkeypatch.setattr(jobs, "finish", store_only)
        identity = UUID(sent[0])
        results = await asyncio.gather(*(execute(identity, jobs, cfg, runtime=worker) for _ in range(2)))
        assert "not_claimed" in results
        if case == "mismatch":
            assert "payload_unavailable" in results
        if case == "checkpoint":
            assert "ownership_expired" in results
            amounts = repo.inspect(period)[0]
            now[0] += timedelta(seconds=40)
            assert jobs.reap() == {"completed": 1}
            assert await execute(identity, jobs, cfg, runtime=worker) == "not_claimed"
            assert repo.inspect(period)[0] == amounts
    assert [stage for stage, _ in calls] == (["original"] if case == "mismatch" else ["original", "reference", "judge"])
    assert len(repo.inspect(period)[1]) == len(calls)
    assert repo.verify_balance(period)
