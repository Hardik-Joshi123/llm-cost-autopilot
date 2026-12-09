from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.exc import OperationalError

from llm_cost_router import settings
from llm_cost_router.benchmarking.fixtures import Probe, invocation, offline_adapters
from llm_cost_router.benchmarking.intelligent import METHOD, benchmark_policy, synthetic_history
from llm_cost_router.benchmarking.metrics import Case
from llm_cost_router.benchmarking.runner import _fixtures_for
from llm_cost_router.core.exceptions import ConfigurationError, ProviderTimeoutError
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.database.routing_decisions import load_decision
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.router.policy import RoutingPolicy
from llm_cost_router.router.prediction_evidence import EvidenceBook, QualityObservation, load_real_evidence
from test_gateway_ledger import setup
from test_streaming_gateway import sse

pytestmark = pytest.mark.integration


def configure(app, mode, policy="cost-first", *, history=True):
    pricing = _fixtures_for(set(MODEL_REGISTRY))
    app.state.pricing_config = pricing
    app.state.pricing_registry = pricing.build_registry(PricingRegistry(records=()))
    app.state.routing_mode = mode
    app.state.routing_policy = benchmark_policy(policy)
    app.state.candidate_credentials = dict.fromkeys(app.state.providers, True)
    snapshot = synthetic_history(pricing, datetime.now(UTC))
    app.state.candidate_history = EvidenceBook(snapshot) if history else EvidenceBook()
    app.state.experimental_routing_evidence = history
    app.state.providers = offline_adapters(5)
    return snapshot


def request(client, payload=None, *, case="success", headers=None):
    data = {"prompt": "Hello", "system_instruction": "Reply briefly", **(payload or {})}
    token = invocation.set(Probe(Case.model_validate({"id": "b11-case", "task": "test", "request": data, "scenario": case})))
    try:
        return client.post("/v1/completions", json=data, headers=headers), invocation.get()
    finally:
        invocation.reset(token)


def decision_for(ledger, packet):
    identity = UUID(packet["financial"]["request_accounting"]["accounting_id"])
    return load_decision(ledger.sessions, identity), ledger.snapshot(identity)[1]


@pytest.mark.parametrize(("mode", "policy", "stream", "executed", "hypothetical"), [
    ("legacy", "cost-first", False, "gpt-4o-mini", None),
    ("shadow", "quality-first", False, "gpt-4o-mini", "claude-sonnet-5"),
    ("intelligent", "cost-first", False, "gemini-3-flash", None),
    ("intelligent", "quality-first", False, "claude-sonnet-5", None),
    ("intelligent", "cost-first", True, "gpt-4o-mini", None),
    ("intelligent", "quality-first", True, "claude-sonnet-5", None),
])
def test_actual_dispatch_pricing_sensitive_data_and_decision(monkeypatch, ledger, tmp_path, mode, policy, stream,
                                                            executed, hypothetical):
    app = setup(monkeypatch, ledger, tmp_path)
    with TestClient(app) as client:
        configure(app, mode, policy)
        response, probe = request(client, {"stream": stream, "prompt": "PRIVATE_PROMPT_B11"})
        assert client.get("/v1/routing-decisions").status_code == 404
    assert response.status_code == 200, response.text
    packet = sse(response.text)[-1][1] if stream else response.json()
    decision, attempts = decision_for(ledger, packet)
    model = MODEL_REGISTRY[executed]
    assert packet["model"] == model.provider_model_name
    assert probe.calls == len(attempts) == 1
    attempt = attempts[0]
    assert (attempt.provider, attempt.requested_model) == (model.provider, model.provider_model_name)
    assert attempt.estimate["price"]["id"] == attempt.evidence["price"]["id"] == f"synthetic-v1-{executed}"
    assert "routing_decision" not in response.text and "PRIVATE_PROMPT_B11" not in response.text
    if mode == "legacy":
        assert decision is None
    else:
        assert decision.attempt_id == attempt.id and decision.execution_target.alias == executed
        assert decision.persistence == "durable" and decision.ranking.policy.id == policy
        assert (decision.hypothetical.alias if decision.hypothetical else None) == hypothetical
        assert "PRIVATE_PROMPT_B11" not in decision.model_dump_json()
        if stream:
            gemini = next(item for item in decision.ranking.candidates if item.eligibility.alias == "gemini-3-flash")
            assert gemini.status == "excluded"


def test_cold_start_blocking_context_and_untrusted_policy(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    with TestClient(app) as client:
        configure(app, "intelligent", history=False)
        good, probe = request(client)
        decision, _ = decision_for(ledger, good.json())
        assert probe.calls == 1 and decision.method == "legacy_cold_start"
        legacy = next(item for item in decision.ranking.candidates if item.eligibility.alias == "gpt-4o-mini")
        assert legacy.eligibility.context.state == "limit_unknown" and legacy.score is None
        app.state.routing_policy = benchmark_policy("blocked-cold-start")
        blocked, probe = request(client)
        assert blocked.json()["error_code"] == "NO_VIABLE_ROUTE" and probe.calls == 0
        app.state.routing_policy = RoutingPolicy(id="strict-context", weights={"cost": 1}, allow_unknown_context=False)
        blocked, probe = request(client)
        assert blocked.json()["error_code"] == "NO_VIABLE_ROUTE" and probe.calls == 0
        forbidden = client.post("/v1/completions", json={"prompt": "hello", "routing_policy": "anything"})
        assert forbidden.status_code == 422


def test_disabled_missing_price_and_final_provider_readiness(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    with TestClient(app) as client:
        configure(app, "intelligent")
        sonnet = MODEL_REGISTRY["claude-sonnet-5"]
        monkeypatch.setitem(MODEL_REGISTRY, sonnet.id, sonnet.model_copy(update={"enabled": False}))
        registry = app.state.pricing_registry
        app.state.pricing_registry = PricingRegistry(records=tuple(
            item for item in registry.records if item.native_model != "gemini-3-flash"
        ))
        response, probe = request(client)
        decision, _ = decision_for(ledger, response.json())
        rows = {row.eligibility.alias: row for row in decision.ranking.candidates}
        assert decision.execution_target.alias == "gpt-4o-mini" and probe.calls == 1
        assert rows["gemini-3-flash"].status == "unrankable"
        assert rows["claude-sonnet-5"].status == "excluded"
        app.state.candidate_credentials = dict.fromkeys(app.state.providers, False)
        response, probe = request(client)
        assert response.json()["error_code"] == "NO_VIABLE_ROUTE" and probe.calls == 0


def test_intelligent_verifier_and_concurrent_correlation(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    headers = {"x-request-id": uuid4().hex, "x-trace-id": uuid4().hex}
    with TestClient(app) as client:
        configure(app, "intelligent")
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = [pool.submit(request, client, {"system_instruction": None}, headers=headers) for _ in range(2)]
            pairs = [result.result() for result in pending]
    decisions = []
    for response, probe in pairs:
        assert response.status_code == 200, response.text
        decision, attempts = decision_for(ledger, response.json())
        assert decision.request_id == headers["x-request-id"] and decision.execution_target.identity.provider == "gemini"
        assert [row.purpose for row in attempts] == ["original", "reference", "judge"]
        assert attempt_ids_match(decision, attempts) and probe.calls == 3
        decisions.append(decision)
    assert decisions[0].id != decisions[1].id and decisions[0].accounting_id != decisions[1].accounting_id


def attempt_ids_match(decision, attempts):
    return attempts[0].id == decision.attempt_id and all(row.request_id == decision.accounting_id for row in attempts)


@pytest.mark.parametrize("stream", [False, True])
def test_decision_persistence_failure_prevents_dispatch(monkeypatch, ledger, tmp_path, stream):
    app = setup(monkeypatch, ledger, tmp_path)

    def reject(*args):
        raise OperationalError(None, None, RuntimeError("SENSITIVE_DATA_MARKER"))

    monkeypatch.setattr("llm_cost_router.database.routing_decisions.persist_decision", reject)
    with TestClient(app) as client:
        configure(app, "intelligent")
        response, probe = request(client, {"stream": stream})
    assert response.status_code == 503 and response.json()["error_code"] == "ACCOUNTING_UNAVAILABLE"
    assert probe.calls == 0 and "SENSITIVE_DATA_MARKER" not in response.text


def test_post_dispatch_failure_preserves_original_decision_without_fallback(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    with TestClient(app) as client:
        configure(app, "intelligent")
        ids = []
        create = app.state.provider_ledger.create_request

        def capture(*args):
            result = create(*args)
            ids.append(result)
            return result

        monkeypatch.setattr(app.state.provider_ledger, "create_request", capture)
        unavailable = AsyncMock(side_effect=ProviderTimeoutError("Offline provider timed out."))
        monkeypatch.setattr(app.state.providers["gemini"], "complete", unavailable)
        response, probe = request(client)
    assert response.status_code == 504 and response.json()["error_code"] == "PROVIDER_TIMEOUT"
    assert unavailable.await_count == 1 and probe.calls == 0
    decision = load_decision(ledger.sessions, ids[0])
    _, attempts = ledger.snapshot(ids[0])
    assert decision.execution_target.identity.provider == "gemini" and attempt_ids_match(decision, attempts)
    assert len(attempts) == 1 and attempts[0].status == "timeout"


def test_synthetic_history_is_rejected_by_production_loader(tmp_path):
    history = synthetic_history(_fixtures_for(set(MODEL_REGISTRY)), datetime.now(UTC))
    path = tmp_path / "synthetic.json"
    path.write_text(history.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError):
        load_real_evidence(path)


def test_active_quality_policy_filters_other_method_before_ranking(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    with TestClient(app) as client:
        history = configure(app, "intelligent", "quality-first")
        original = next(row for row in history.records if isinstance(row, QualityObservation)
                        and row.identity.native_model == "claude-sonnet-5" and row.mode == "unary")
        mixed = original.model_copy(update={"method": METHOD.model_copy(update={"method": "unrelated"}), "id": "unrelated"})
        app.state.candidate_history = EvidenceBook(history.model_copy(update={"records": (*history.records, mixed)}))
        response, _ = request(client)
    decision, _ = decision_for(ledger, response.json())
    assert decision.execution_target.alias == "claude-sonnet-5"
    named = next(row for row in decision.ranking.candidates if row.eligibility.alias == "claude-sonnet-5")
    quality = next(item for item in named.objectives if item.objective == "quality")
    assert quality.evidence.used == 5 and quality.evidence.filtered == 1


@pytest.mark.parametrize("mode", ["shadow", "intelligent"])
def test_profile_failure_uses_classified_safe_behavior(monkeypatch, ledger, tmp_path, mode):
    app = setup(monkeypatch, ledger, tmp_path)

    def invalid_profiles(*args, **kwargs):
        raise RuntimeError("SENSITIVE_PROFILE_PAYLOAD")

    monkeypatch.setattr("llm_cost_router.api.routes._shadow_candidates", invalid_profiles)
    with TestClient(app) as client:
        configure(app, mode)
        response, probe = request(client)
    assert "SENSITIVE_PROFILE_PAYLOAD" not in response.text
    if mode == "shadow":
        decision, attempts = decision_for(ledger, response.json())
        assert decision.ranking.status == "unavailable" and decision.hypothetical is None
        assert response.status_code == 200 and len(attempts) == probe.calls == 1
    else:
        assert response.status_code == 503 and response.json()["error_code"] == "MODEL_UNAVAILABLE" and probe.calls == 0


@pytest.mark.parametrize("mode", ["legacy", "shadow", "intelligent"])
def test_missing_operator_file_startup_behavior(monkeypatch, ledger, tmp_path, mode):
    app = setup(monkeypatch, ledger, tmp_path)
    config = settings.get_settings().model_copy(update={"routing_mode": mode, "routing_policy_file": None})
    monkeypatch.setattr(settings, "get_settings", lambda: config)
    if mode == "intelligent":
        with pytest.raises(ConfigurationError, match="policy is unavailable"), TestClient(app):
            pytest.fail("Invalid intelligent policy should fail startup.")
    else:
        with TestClient(app):
            assert app.state.routing_policy is None and app.state.routing_mode == mode
