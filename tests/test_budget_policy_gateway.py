from decimal import Decimal
from uuid import UUID
import asyncio
from contextlib import asynccontextmanager
from typing import get_args

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import select

from llm_cost_router import settings
from llm_cost_router.budget import routing
from llm_cost_router.budget.allocation import Allocations
from llm_cost_router.budget.policy import BudgetPolicy
from llm_cost_router.classifier.complexity import Level
from llm_cost_router.cost.pricing import PricingRates, PricingRegistry
from llm_cost_router.database.budget_policy_models import BudgetRoutingRecord
from llm_cost_router.evaluation.judge import JudgeEnvironment
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.router.policy import Weights
from llm_cost_router.router.policy_config import PolicyDocument
from llm_cost_router.verification.selective import SelectiveVerification
from llm_cost_router.workers.payload import PayloadCipher
from llm_cost_router.workers.publisher import Publisher
from llm_cost_router.workers.repository import Jobs
from llm_cost_router.workers.runtime import execute
from llm_cost_router.workers.scheduling import Scheduling
from test_budget_gateway import application
from test_budget_policies import bind
from test_intelligent_gateway import configure, decision_for, request
from test_durable_jobs import config
from test_reliability_gateway import enable
from test_request_idempotency import authority, headers
from test_selective_verification import mock_adapter, override, policy
from test_streaming_gateway import sse

CHEAP = "gpt-4o-mini"
PREFERRED = "gpt-4o"


def routing_fixture(app, *, threshold=".60", cross=False, history=True):
    configure(app, "intelligent", "quality-first", history=history)
    state = app.state
    state.routing_policy = state.routing_policy.model_copy(update={
        "allow": (CHEAP, PREFERRED, "claude-haiku-4-5") if cross else (CHEAP, PREFERRED),
        "min_quality": Decimal(threshold),
        "weights": Weights(quality=Decimal(100), latency=Decimal(1)),
        "allow_scenario_cost": True,
    })
    records = []
    for record in state.pricing_registry.records:
        if record.native_model in (CHEAP, PREFERRED):
            rate = Decimal("100") if record.native_model == PREFERRED else Decimal("2")
            record = record.model_copy(update={"rates": PricingRates(standard_input=Decimal(2), standard_output=rate)})
        records.append(record)
    state.pricing_registry = PricingRegistry(records=tuple(records))


@pytest.mark.parametrize(("case", "stream", "expected", "status"), [
    ("comfortable", False, PREFERRED, 200),
    ("tight", False, CHEAP, 200),
    ("tight", True, CHEAP, 200),
    ("quality", False, None, 409),
    ("none", False, None, 409),
    ("unguarded_router", False, None, 409),
    ("unknown_quality", False, None, 500),
])
def test_financial_filter_uses_actual_gateway_without_bypassing_required_quality(
    monkeypatch, ledger, tmp_path, case, stream, expected, status,
):
    capacity = "1" if case == "comfortable" else "0" if case == "none" else ".002"
    app, repo, period = application(monkeypatch, ledger, tmp_path, capacity)
    with TestClient(app) as client:
        bound = app.state.provider_ledger.budgets
        bind(bound, financial=case != "unguarded_router", warn=True)
        routing_fixture(app, threshold=".80" if case == "quality" else ".60", cross=True, history=case != "unknown_quality")
        response, probe = request(client, {"max_tokens": 20, "stream": stream, "prompt": "A private fixture."})
    assert response.status_code == status and probe.calls == (1 if expected else 0), response.text
    with ledger.sessions() as session:
        audit = session.scalar(select(BudgetRoutingRecord))
    if expected:
        packet = sse(response.text)[-1][1] if stream else response.json()
        decision, attempts = decision_for(ledger, packet)
        assert decision.execution_target.alias == expected and audit.attempt_id == attempts[0].id
        assert audit.payload["preferred"]["alias"] == PREFERRED
        assert audit.result == "reserved"
        if case == "tight":
            assert {r["reason"] for r in audit.payload["candidates"]} == {
                "fits_snapshot", "capacity_unavailable", "provider_transition_not_authorized",
            }
        assert "private fixture" not in repr(audit.payload) and Allocations(repo).verify(period)
    elif case in ("quality", "none"):
        assert audit.result == "denied" and audit.reason == "capacity_unavailable"
        assert not repo.inspect(period)[1]
        if case == "quality":
            assert CHEAP not in {r["alias"] for r in audit.payload["candidates"]}
            candidates = {r["eligibility"]["alias"]: r for r in audit.payload["ranking"]["candidates"]}
            assert "mandatory_threshold_failed" in candidates[CHEAP]["reasons"]
    else:
        assert audit is None


def test_snapshot_race_preserves_denied_evidence_and_never_dispatches(monkeypatch, ledger, tmp_path):
    app, repo, period = application(monkeypatch, ledger, tmp_path, ".002")
    persist = routing.persist_plan

    def race(*args):
        persist(*args)
        repo.revise(period, capacity=Decimal(0), revision=1)

    monkeypatch.setattr(routing, "persist_plan", race)
    with TestClient(app) as client:
        routing_fixture(app)
        bind(app.state.provider_ledger.budgets, financial=True)
        response, probe = request(client, {"max_tokens": 20})
    assert response.status_code == 409 and probe.calls == 0
    assert response.json()["error_code"] == "BUDGET_CAPACITY_UNAVAILABLE"
    with ledger.sessions() as session:
        row = session.scalar(select(BudgetRoutingRecord))
        assert row.result == "denied" and row.reason == "capacity_unavailable"
        assert row.request_id is not None and row.attempt_id is None
        assert row.payload["selected"]["alias"] == CHEAP and row.payload["snapshot"]["revision"] == 1
    assert not repo.inspect(period)[1]


def test_actual_config_startup_replay_after_exhaustion_and_no_extra_warning(monkeypatch, ledger, tmp_path):
    app, repo, period = application(monkeypatch, ledger, tmp_path, ".002")
    bind(repo, financial=True, warn=True)
    assert isinstance(repo.policy, BudgetPolicy)
    config = tmp_path / "b19.json"
    config.write_text(repo.policy.model_dump_json(), encoding="utf8")
    cfg = settings.get_settings().model_copy(update={"budget_policy_file": config, "routing_mode": "intelligent"})
    routing_file = tmp_path / "routing.json"
    from llm_cost_router.benchmarking.intelligent import benchmark_policy
    initial = benchmark_policy("quality-first")
    routing_file.write_text(PolicyDocument(version="routing-policy-document-v1", active_policy=initial.id,
                                          policies=(initial,)).model_dump_json(), encoding="utf8")
    cfg = cfg.model_copy(update={"routing_policy_file": routing_file})
    monkeypatch.setattr(settings, "get_settings", lambda: cfg)
    with TestClient(app) as client:
        routing_fixture(app)
        authority(app, app.state.provider_ledger)
        body = {"max_tokens": 20, "prompt": "synthetic priority request"}
        first, hit = request(client, body, headers=headers())
        assert first.status_code == 200, first.text
        repo.revise(period, capacity=Decimal(0), revision=1)
        current = repo.warnings(period)[0]
        replay, duplicate = request(client, body, headers=headers())
        denied, no_call = request(client, {"max_tokens": 20})
        explicit = client.post("/v1/completions", json={"prompt": "test", "max_tokens": 20, "model": PREFERRED})
    assert (hit.calls, duplicate.calls, no_call.calls) == (1, 0, 0)
    assert replay.json() == first.json() and replay.headers["Idempotency-Replayed"] == "true"
    assert denied.status_code == 409 and explicit.status_code == 422
    assert repo.warnings(period)[0] and [x.id for x in current] == [x.id for x in repo.warnings(period)[0]]
    parent = UUID(first.json()["financial"]["request_accounting"]["accounting_id"])
    assert len(Allocations(repo).period(period, request_id=parent).attempts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["funded", "budget_denied", "optional_denied", "policy_changed"])
async def test_worker_financial_scope_guards_warning_and_allocation(monkeypatch, ledger, tmp_path, case):
    app, repo, period = application(monkeypatch, ledger, tmp_path, "1")
    cfg = config()
    selected = policy(reference=False, **(
        {"default_scope": "optional", "optional_complexity": get_args(Level)} if case == "optional_denied" else {}
    ))
    published = []
    async with app.router.lifespan_context(app):
        override(app, selected)
        from test_budget_gateway import priced

        priced(app)
        counted = mock_adapter(app, monkeypatch)
        runtime = enable(app)
        jobs = Jobs(app.state.provider_ledger, guarded=True)
        bind(jobs.ledger.budgets, warn=True)
        app.state.durable_verification = Scheduling(Publisher(jobs, published.append), PayloadCipher(cfg.background_payload_key), 90, 5)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            response = await client.post("/v1/completions", json={"prompt": "An offline fixture question."})
        assert response.status_code == 200 and len(published) == 1
        if case in ("budget_denied", "optional_denied"):
            repo.revise(period, capacity=repo.inspect(period)[0].spent, revision=1)
        elif case == "policy_changed":
            bind(jobs.ledger.budgets, unknown="block_chargeable", warn=True)
        env = JudgeEnvironment(MODEL_REGISTRY, app.state.providers, app.state.candidate_credentials,
                               app.state.pricing_config, app.state.pricing_registry)

        @asynccontextmanager
        async def worker(_):
            yield SelectiveVerification("selective", selected, env, origin="synthetic_fixture"), runtime

        job = UUID(published[0])
        results = await asyncio.gather(*(execute(job, jobs, cfg, runtime=worker) for _ in range(2)))
        assert "not_claimed" in results
        if case == "policy_changed":
            assert "payload_unavailable" in results
        elif case in ("budget_denied", "optional_denied"):
            assert any(result.endswith("budget_denied") for result in results)
        events = [row.id for row in repo.warnings(period)[0]]
        assert await execute(job, jobs, cfg, runtime=worker) == "not_claimed"
        assert [row.id for row in repo.warnings(period)[0]] == events
    allocation = Allocations(repo)
    assert [p for p, _ in counted] == (["original", "judge"] if case == "funded" else ["original"])
    assert len(allocation.period(period).attempts) == len(counted) and allocation.verify(period)
