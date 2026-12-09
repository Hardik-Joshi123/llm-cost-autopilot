import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid5

import httpx
import pytest

from llm_cost_router.cost.ledger import LedgerConflict
from llm_cost_router.database.job_guard import active_claim
from llm_cost_router.evaluation.judge import JudgeEnvironment
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.verification.selective import SelectiveVerification
from llm_cost_router.workers.payload import PayloadCipher
from llm_cost_router.workers.publisher import Publisher
from llm_cost_router.workers.repository import Jobs
from llm_cost_router.workers.runtime import execute
from llm_cost_router.workers.scheduling import Scheduling
from test_durable_jobs import BODY, config, new_job
from test_gateway_ledger import setup
from test_reliability_gateway import accounts, enable
from test_selective_verification import mock_adapter, override, policy


def test_safe_unstarted_recovery_fences_previous_owner_once(ledger):
    now = [datetime.now(UTC)]
    jobs = Jobs(ledger, guarded=True, clock=lambda: now[0])
    from test_durable_jobs import with_response
    from uuid import uuid4
    request, answer = with_response(ledger)
    identity = uuid4()
    jobs.schedule(identity, request, answer, None, policy_id="fixture", fingerprint="f"*64,
                  payload=b"opaque", queue_seconds=120, execution_seconds=1)
    first = jobs.claim(identity)
    assert first is not None
    now[0] += timedelta(seconds=32)
    assert jobs.recover_unstarted(identity)
    second = jobs.claim(identity)
    assert second and first.token != second.token and first.request_id == second.request_id
    token = active_claim.set(first.token)
    try:
        with pytest.raises(LedgerConflict):
            ledger.prepare_attempt(request, purpose="judge", provider="openai", requested_model="gpt-4o", predecessor=answer)
    finally:
        active_claim.reset(token)
    now[0] += timedelta(seconds=32)
    assert not jobs.recover_unstarted(identity)


@pytest.mark.parametrize("possible_dispatch", [False, True])
def test_prepared_or_possibly_dispatched_step_cannot_be_reclaimed(ledger, possible_dispatch):
    now = [datetime.now(UTC)]
    jobs = Jobs(ledger, guarded=True, clock=lambda: now[0])
    identity, request, answer = new_job(jobs)
    claim = jobs.claim(identity)
    assert claim is not None
    token = active_claim.set(claim.token)
    try:
        attempt = ledger.prepare_attempt(request, purpose="judge", provider="openai", requested_model="gpt-4o", predecessor=answer)
        with pytest.raises(LedgerConflict):
            ledger.prepare_attempt(request, purpose="judge", provider="openai", requested_model="gpt-4o", predecessor=answer)
        if possible_dispatch:
            ledger.mark_dispatched(attempt)
    finally:
        active_claim.reset(token)
    now[0] += timedelta(seconds=40)
    assert not jobs.recover_unstarted(identity)
    assert jobs.reap() == {"reconciliation_required" if possible_dispatch else "interrupted": 1}
    recorded = jobs.status(identity)["steps"]
    assert recorded[0]["id"] == uuid5(identity, "judge")
    assert recorded[0]["state"] == ("dispatched" if possible_dispatch else "prepared")


@pytest.mark.asyncio
async def test_active_worker_steps_and_result_repair_without_new_calls(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    cfg = config()
    now = [datetime.now(UTC)]
    jobs = Jobs(ledger, guarded=True, clock=lambda: now[0])
    sent = []
    selected = policy(reference=True)
    async with app.router.lifespan_context(app):
        reliability = enable(app)
        override(app, selected)
        calls = mock_adapter(app, monkeypatch)
        app.state.durable_verification = Scheduling(Publisher(jobs, sent.append), PayloadCipher(cfg.background_payload_key), 90, 5)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            assert (await client.post("/v1/completions", json=BODY)).status_code == 200
        identity = UUID(sent[0])
        env = JudgeEnvironment(MODEL_REGISTRY, app.state.providers, app.state.candidate_credentials,
                               app.state.pricing_config, app.state.pricing_registry)

        @asynccontextmanager
        async def runtime(_):
            yield SelectiveVerification("selective", selected, env, origin="synthetic_fixture"), reliability

        checkpoint = []
        def lose_terminal(claim, *, reason, result=None):
            assert result is not None and jobs.checkpoint(claim, reason, result)
            checkpoint.append((claim, reason, result))
            return False

        monkeypatch.setattr(jobs, "finish", lose_terminal)
        outcomes = await asyncio.gather(execute(identity, jobs, cfg, runtime=runtime),
                                       execute(identity, jobs, cfg, runtime=runtime))
        assert sorted(outcomes) == ["not_claimed", "ownership_expired"]
        assert [stage for stage, _ in calls] == ["original", "reference", "judge"]
        claim, reason, result = checkpoint[0]
        assert jobs.checkpoint(claim, reason, result)
        with pytest.raises(LedgerConflict):
            jobs.checkpoint(claim, "conflicting", result)
        now[0] += timedelta(seconds=40)
        assert jobs.reap() == {"completed": 1}
        assert await execute(identity, jobs, cfg, runtime=runtime) == "not_claimed"
    assert jobs.status(identity)["state"] == "completed"
    assert [step["purpose"] for step in jobs.status(identity)["steps"]] == ["reference", "judge"]
    assert len(accounts(ledger)[0][1]) == len(calls) == 3
