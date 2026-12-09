import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

from cryptography.fernet import Fernet
import httpx
from kombu.exceptions import OperationalError
from pydantic import SecretStr
import pytest

from llm_cost_router import settings
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.cost.ledger import LedgerConflict
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.database.background_models import BackgroundJob
from llm_cost_router.database.job_guard import active_claim
from llm_cost_router.evaluation.judge import JudgeEnvironment
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.verification.selective import SelectiveVerification
from llm_cost_router.workers import celery_app
from llm_cost_router.workers.payload import PayloadCipher, PayloadUnavailable
from llm_cost_router.workers.publisher import Publisher
from llm_cost_router.workers.repository import Jobs
from llm_cost_router.workers.runtime import execute
from llm_cost_router.workers.scheduling import Scheduling
from test_gateway_ledger import setup
from test_judge_evaluation import settings as judge_settings
from test_provider_fallback import ALTERNATIVE, install
from test_reliability_gateway import accounts, enable, sdk_error
from test_selective_verification import mock_adapter, override, policy

BODY = {"prompt": "A private case with a descriptive answer."}


def config():
    return settings.get_settings().model_copy(update={
        "background_payload_key": SecretStr(Fernet.generate_key().decode("ascii")),
    })


def with_response(ledger):
    request = ledger.create_request(uuid4().hex, uuid4().hex)
    attempt = ledger.prepare_attempt(request, purpose="original", provider="openai", requested_model="gpt-4o-mini")
    ledger.mark_dispatched(attempt)
    ledger.finalize(attempt, AttemptEvidence(status="completed", outcome="completed", received_response=True))
    return request, attempt


def new_job(jobs):
    request, answer = with_response(jobs.ledger)
    job = uuid4()
    jobs.schedule(job, request, answer, None, policy_id="fixture", fingerprint="f" * 64,
                  payload=b"opaque", queue_seconds=30, execution_seconds=1)
    return job, request, answer


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_gateway_durably_schedules_and_worker_evaluates_once(stream, monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    cfg = config()
    sent = []
    jobs = Jobs(ledger)
    selected = policy(reference=True)
    async with app.router.lifespan_context(app):
        runtime = enable(app)
        override(app, selected)
        calls = mock_adapter(app, monkeypatch)
        app.state.durable_verification = Scheduling(Publisher(jobs, sent.append), PayloadCipher(cfg.background_payload_key), 90, 5)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            response = await client.post("/v1/completions", json={**BODY, "stream": stream})
        assert response.status_code == 200 and len(sent) == 1 and len(sent[0]) == 36
        assert [kind for kind, _ in calls] == ["original"]
        identity = UUID(sent[0])
        parent, attempts = accounts(ledger)[0]
        assert len(attempts) == 1 and parent.verification == "scheduled"
        assert jobs.status(identity)["state"] == "published"
        with ledger.sessions() as session:
            data = session.get(BackgroundJob, identity).payload
            assert BODY["prompt"].encode() not in data and b"candidate answer" not in data
        env = JudgeEnvironment(MODEL_REGISTRY, app.state.providers, app.state.candidate_credentials,
                               app.state.pricing_config, app.state.pricing_registry)

        @asynccontextmanager
        async def mock_runtime(_):
            yield SelectiveVerification("selective", selected, env, origin="synthetic_fixture"), runtime

        results = await asyncio.gather(execute(identity, jobs, cfg, runtime=mock_runtime),
                                       execute(identity, jobs, cfg, runtime=mock_runtime))
        assert "not_claimed" in results
        assert await execute(identity, jobs, cfg, runtime=mock_runtime) == "not_claimed"
    parent, rows = accounts(ledger)[0]
    assert [r.purpose for r in rows] == ["original", "reference", "judge"]
    assert rows[1].predecessor_id == rows[0].id and rows[2].predecessor_id == rows[1].id
    assert parent.verification == "completed" and jobs.status(identity)["state"] == "completed"
    assert jobs.status(identity)["result"]["foreground_attempt"] == str(rows[0].id)
    with ledger.sessions() as session:
        assert session.get(BackgroundJob, identity).payload is None


def test_failed_publish_preserves_intent_and_rediscovery_is_safe(ledger):
    jobs = Jobs(ledger)
    identity, request, _ = new_job(jobs)
    def fault(_):
        raise OperationalError("private broker URL")
    assert not Publisher(jobs, fault).publish(identity)
    assert jobs.status(identity)["reason"] == "publication_unconfirmed"
    assert jobs.pending() == (identity,)
    deliveries = []
    assert Publisher(jobs, deliveries.append).publish(identity)
    assert deliveries == [str(identity)] and not jobs.pending()
    assert aggregate_request(ledger, request).verification == "scheduled"


@pytest.mark.parametrize("window", ["unclaimed", "before_preparation", "prepared", "dispatched", "settled"])
def test_expiry_interruptions_are_irreversible_and_preserve_charge_evidence(ledger, window):
    clock = [datetime.now(UTC)]
    jobs = Jobs(ledger, clock=lambda: clock[0])
    identity, request, answer = new_job(jobs)
    claim = None if window == "unclaimed" else jobs.claim(identity)
    if window in ("prepared", "dispatched", "settled"):
        assert claim
        context = active_claim.set(claim.token)
        try:
            attempt = ledger.prepare_attempt(request, purpose="judge", provider="openai", requested_model="gpt-4o", predecessor=answer)
            if window != "prepared":
                ledger.mark_dispatched(attempt)
            if window == "settled":
                ledger.finalize(attempt, AttemptEvidence(status="completed", received_response=True, outcome="completed"))
        finally:
            active_claim.reset(context)
    clock[0] += timedelta(seconds=40)
    expected = "expired" if window == "unclaimed" else (
        "reconciliation_required" if window in ("dispatched", "settled") else "interrupted"
    )
    assert jobs.reap() == {expected: 1}
    assert jobs.claim(identity) is None
    assert jobs.status(identity)["state"] == expected
    if claim:
        token = active_claim.set(claim.token)
        try:
            with pytest.raises(LedgerConflict):
                ledger.prepare_attempt(request, purpose="judge", provider="openai", requested_model="gpt-4o", predecessor=answer)
            if window == "prepared":
                with pytest.raises(LedgerConflict):
                    ledger.mark_dispatched(attempt)
        finally:
            active_claim.reset(token)
    result = aggregate_request(ledger, request)
    assert result.verification == "failed" and result.total is None


def test_repository_atomic_claim_on_concurrent_connections(ledger):
    jobs = Jobs(ledger)
    identity, _, _ = new_job(jobs)
    with ThreadPoolExecutor(max_workers=4) as pool:
        claims = list(pool.map(jobs.claim, [identity] * 8))
    assert sum(claim is not None for claim in claims) == 1


@pytest.mark.asyncio
async def test_reloaded_payload_is_authorized_and_celery_task_has_no_retry(monkeypatch, ledger):
    jobs = Jobs(ledger)
    ident, request, _ = new_job(jobs)
    cfg = config()
    runtime = AsyncMock()
    assert await execute(ident, jobs, cfg, runtime=runtime) == "payload_unavailable"
    assert runtime.call_count == 0
    assert jobs.status(ident)["state"] == "failed" and aggregate_request(ledger, request).verification == "failed"
    worker = celery_app.make_app(cfg, broker="memory://")
    worker.conf.task_always_eager = True
    worker.conf.task_eager_propagates = True
    calls = []
    monkeypatch.setattr(celery_app, "run_job", lambda value, cfg: calls.append(value) or "not_claimed")
    celery_app.sender(worker)(str(ident))
    celery_app.sender(worker)("invalid")
    assert calls == [ident] and worker.tasks[celery_app.TASK].max_retries == 0
    assert worker.conf.accept_content == ["json"] and worker.conf.task_acks_late is False
    assert worker.conf.task_routes[celery_app.TASK]["queue"] == celery_app.QUEUE
    with pytest.raises(PayloadUnavailable):
        PayloadCipher(None)


def test_fallback_answer_owns_durable_job(monkeypatch, ledger, tmp_path):
    from fastapi.testclient import TestClient
    app = setup(monkeypatch, ledger, tmp_path)
    jobs = Jobs(ledger)
    with TestClient(app) as client:
        override(app, policy(judge=judge_settings(allow_cross_provider=True)))
        install(app, monkeypatch, AsyncMock(side_effect=sdk_error(503)))
        app.state.durable_verification = Scheduling(Publisher(jobs, lambda _: None),
                                                     PayloadCipher(config().background_payload_key), 90, 5)
        response = client.post("/v1/completions", json=BODY)
    assert response.status_code == 200 and response.json()["model_used"] == ALTERNATIVE
    parent, attempts = accounts(ledger)[0]
    with ledger.sessions() as session:
        job = session.query(BackgroundJob).one()
        assert job.answer_attempt_id == attempts[-1].id and job.request_id == parent.id
    assert attempts[-1].purpose == "fallback" and parent.verification == "scheduled"
