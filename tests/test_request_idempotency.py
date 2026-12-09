import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
import httpx
from pydantic import SecretStr
import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from llm_cost_router.api.idempotency import RequestIdempotency
from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.core.exceptions import ProviderTimeoutError
from llm_cost_router.database.idempotency_models import RequestReplay
from llm_cost_router.database.session import get_db_session
from test_gateway_ledger import foreground, setup
from test_provider_fallback import ALTERNATIVE, install as fallback
from test_quality_recovery_gateway import BODY as QUALITY_BODY, configure, fake
from test_reliability_gateway import BODY, accounts, enable, sdk_error
from llm_cost_router.reliability.policy import RetryPolicy


def authority(app, ledger, *, mode="isolated", clock=None):
    opts = {"clock": clock} if clock else {}
    engine = RequestIdempotency(ledger, SecretStr(Fernet.generate_key().decode()), mode, "operator-test", 30, **opts)
    app.state.request_idempotency = engine
    return engine


def headers(key="demo-key"):
    return {"idempotency-key": key}


def test_unkeyed_requests_remain_independent_and_key_conflicts_are_safe(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    send = AsyncMock(return_value=foreground())
    with TestClient(app) as client:
        authority(app, ledger)
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        plain = [client.post("/v1/completions", json=BODY) for _ in range(2)]
        original = client.post("/v1/completions", json=BODY, headers=headers())
        replay = client.post("/v1/completions", json=dict(reversed(list(BODY.items()))), headers=headers())
        conflict = client.post("/v1/completions", json={**BODY, "temperature": 0}, headers=headers())
        stream = client.post("/v1/completions", json={**BODY, "stream": True}, headers=headers())
        malformed = client.post("/v1/completions", json=BODY, headers=headers("x" * 129))
    assert all(response.status_code == 200 for response in plain)
    assert original.status_code == replay.status_code == 200 and original.json() == replay.json()
    assert original.headers["x-request-id"] != replay.headers["x-request-id"]
    assert replay.headers["Idempotency-Replayed"] == "true"
    assert conflict.status_code == 409 and conflict.json()["error_code"] == "IDEMPOTENCY_CONFLICT"
    assert stream.status_code == malformed.status_code == 400
    assert send.await_count == len(accounts(ledger)) == 3
    with ledger.sessions() as session:
        row = session.scalar(select(RequestReplay))
        assert row.key_digest != "demo-key" and b"hello" not in row.ciphertext


def test_canonical_fingerprint_preserves_order_whitespace_and_explicit_zero(ledger):
    engine = RequestIdempotency(ledger, SecretStr(Fernet.generate_key().decode()), "isolated", "test", 30)
    bodies = [
        CompletionRequest(prompt="hello"),
        CompletionRequest(prompt=" hello"),
        CompletionRequest(prompt="hello", temperature=0),
        CompletionRequest(messages=[{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]),
        CompletionRequest(messages=[{"role": "assistant", "content": "b"}, {"role": "user", "content": "a"}]),
    ]
    assert len({engine.fingerprint(body) for body in bodies}) == len(bodies)


@pytest.mark.asyncio
async def test_concurrent_asgi_distinguishes_in_progress_then_replay(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    started, release = asyncio.Event(), asyncio.Event()

    async def generate(_):
        started.set()
        await release.wait()
        return foreground()

    async with app.router.lifespan_context(app):
        authority(app, ledger)
        monkeypatch.setattr(app.state.providers["openai"], "complete", generate)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            owner = asyncio.create_task(client.post("/v1/completions", json=BODY, headers=headers()))
            await asyncio.wait_for(started.wait(), 5)
            duplicate = await client.post("/v1/completions", json=BODY, headers=headers())
            release.set()
            original = await owner
            replay = await client.post("/v1/completions", json=BODY, headers=headers())
    assert duplicate.status_code == 409 and duplicate.json()["error_code"] == "IDEMPOTENCY_IN_PROGRESS"
    assert original.json() == replay.json() and len(accounts(ledger)) == 1


def test_trusted_scope_is_injected_by_server_and_namespaces_replays(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    send = AsyncMock(return_value=foreground())

    def scoped(identity):
        async def run(scope, receive, send):
            if scope["type"] == "http" and identity is not None:
                scope["llm_trusted_caller"] = identity
            return await app(scope, receive, send)
        return run

    with TestClient(app):
        authority(app, ledger, mode="trusted_scope")
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        untrusted = TestClient(scoped(None)).post("/v1/completions", json=BODY,
                                                  headers={**headers(), "x-tenant-id": "first"})
        for scope in ("first", "second"):
            caller = TestClient(scoped(scope))
            first = caller.post("/v1/completions", json=BODY, headers=headers())
            replay = caller.post("/v1/completions", json=BODY, headers=headers())
            assert first.status_code == 200 and replay.headers["Idempotency-Replayed"] == "true"
    assert untrusted.status_code == 400 and send.await_count == 2


@pytest.mark.parametrize("branch", ["retry", "fallback", "replacement"])
def test_replay_binds_the_actual_delivered_model_and_workflow(monkeypatch, ledger, tmp_path, branch):
    app = setup(monkeypatch, ledger, tmp_path)
    body = QUALITY_BODY if branch == "replacement" else BODY
    with TestClient(app) as client:
        authority(app, ledger)
        if branch == "retry":
            enable(app, retry=RetryPolicy(allowed=("timeout",), max_attempts=2, allow_ambiguous_dispatch=True,
                                         base_seconds=.001, jitter="none"))
            monkeypatch.setattr(app.state.providers["openai"], "complete",
                                AsyncMock(side_effect=[ProviderTimeoutError("private"), foreground()]))
        elif branch == "fallback":
            fallback(app, monkeypatch, AsyncMock(side_effect=sdk_error(503)))
        else:
            configure(app)
            fake(app, monkeypatch, "8", "9")
        initial = client.post("/v1/completions", json=body, headers=headers())
        replay = client.post("/v1/completions", json=body, headers=headers())
    assert initial.status_code == replay.status_code == 200
    assert initial.json() == replay.json()
    expected = {"retry": "gpt-4o-mini", "fallback": ALTERNATIVE, "replacement": "gpt-4o"}
    assert replay.json()["model_used"] == expected[branch]
    if branch == "replacement":
        assert replay.headers["x-quality-recovery"] == "alternative_selected"
    assert len(accounts(ledger)) == 1


def test_expired_missing_and_swapped_ciphertext_never_regenerates(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    clock = [datetime.now(UTC)]
    send = AsyncMock(return_value=foreground())
    with TestClient(app) as client:
        engine = authority(app, ledger, clock=lambda: clock[0])
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        for key in ("a", "b", "c"):
            assert client.post("/v1/completions", json=BODY, headers=headers(key)).status_code == 200
        with get_db_session(ledger.sessions) as session:
            rows = {row.key_digest: row for row in session.scalars(select(RequestReplay))}
            rows[engine.digest("key", "b")].ciphertext = rows[engine.digest("key", "a")].ciphertext
            rows[engine.digest("key", "c")].ciphertext = None
        for key in ("b", "c"):
            reply = client.post("/v1/completions", json=BODY, headers=headers(key))
            assert reply.json()["error_code"] == "IDEMPOTENCY_REPLAY_UNAVAILABLE"
        clock[0] += timedelta(seconds=31)
        assert engine.purge() == 2
        assert client.post("/v1/completions", json=BODY, headers=headers("a")).status_code == 409
        authority(app, ledger)
        assert client.post("/v1/completions", json=BODY, headers=headers("new")).status_code == 503
    assert send.await_count == 3


@pytest.mark.parametrize("storage", [False, True])
def test_unavailable_claim_and_ambiguous_dispatch_do_not_repeat(monkeypatch, ledger, tmp_path, storage):
    app = setup(monkeypatch, ledger, tmp_path)
    send = AsyncMock(side_effect=ProviderTimeoutError("private"))
    with TestClient(app) as client:
        engine = authority(app, ledger)
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        if storage:
            def unavailable(*args):
                raise OperationalError(None, None, RuntimeError("private"))
            monkeypatch.setattr(engine, "claim", unavailable)
        first = client.post("/v1/completions", json=BODY, headers=headers())
        second = client.post("/v1/completions", json=BODY, headers=headers())
    assert first.status_code == (503 if storage else 504)
    assert second.json()["error_code"] == ("IDEMPOTENCY_UNAVAILABLE" if storage else "IDEMPOTENCY_RECONCILIATION_REQUIRED")
    assert send.await_count == (0 if storage else 1)


def test_reference_arithmetic_counts_only_successful_replays():
    from decimal import Decimal

    operations, submissions_each = 100, 3
    price = Decimal(".002")
    baseline = operations * submissions_each
    assert baseline * price == Decimal(".600")
    assert operations * price == Decimal(".200")
    assert (baseline - operations) * price == Decimal(".400")
    assert round(100 * (baseline - operations) / baseline, 2) == 66.67
    assert sum(state == "replay" for state in ("conflict", "reconciliation", "unavailable", "replay")) == 1
