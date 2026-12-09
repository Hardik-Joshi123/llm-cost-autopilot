from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from llm_cost_router.benchmarking.circuit_fixture import SharedCircuitFixture
from llm_cost_router.core.exceptions import CircuitOpenError, ReliabilityStateUnavailable
from llm_cost_router.reliability.degradation import DegradationPolicy
from llm_cost_router.reliability.policy import CircuitPolicy, ReliabilityPolicy
from llm_cost_router.reliability.redis_circuit import RedisCircuit
from llm_cost_router.reliability.runtime import Reliability
from test_gateway_ledger import foreground, setup
from test_reliability_gateway import BODY, KEY, accounts

POLICY = CircuitPolicy(enabled=True, backend="redis", namespace="fixture", failure_threshold=1, cooldown_seconds=1)


def test_offline_shared_protocol_concurrent_trial_and_stale_fence():
    store = SharedCircuitFixture()
    a, b = RedisCircuit(POLICY, store), RedisCircuit(POLICY, store)
    old = a.acquire(KEY)
    a.record(old, "failure")
    assert b.state(KEY) == "open"
    with pytest.raises(CircuitOpenError):
        b.acquire(KEY)
    a.record(old, "success")
    assert b.state(KEY) == "open"
    store.now += 1001

    def compete(i):
        try:
            return (a if i % 2 else b).acquire(KEY)
        except CircuitOpenError:
            return None
    with ThreadPoolExecutor(max_workers=6) as pool:
        trials = [row for row in pool.map(compete, range(24)) if row]
    assert len(trials) == 1 and trials[0].trial
    store.now += 660001
    recovered = b.acquire(KEY)
    a.record(trials[0], "success")
    with pytest.raises(CircuitOpenError):
        a.acquire(KEY)
    b.record(recovered, "success")
    assert a.state(KEY) == "closed"


def test_unknown_admission_never_issues_second_trial():
    store = SharedCircuitFixture()
    a, b = RedisCircuit(POLICY, store), RedisCircuit(POLICY, store)
    a.record(a.acquire(KEY), "failure")
    store.now += 1001
    store.dropped_reply = True
    with pytest.raises(ReliabilityStateUnavailable):
        a.acquire(KEY)
    with pytest.raises(CircuitOpenError):
        b.acquire(KEY)
    with pytest.raises(ReliabilityStateUnavailable):
        RedisCircuit(POLICY.model_copy(update={"failure_threshold": 2}), store).state(KEY)


def test_gateway_redis_state_failure_prevents_intent_and_dispatch(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    send = AsyncMock(return_value=foreground())
    offline = SharedCircuitFixture()
    offline.offline = True
    with TestClient(app) as client:
        app.state.reliability = Reliability(ReliabilityPolicy(id="shared", circuit=POLICY), redis_client=offline)
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        result = client.post("/v1/completions", json=BODY)
    assert result.status_code == 503 and result.json()["error_code"] == "RELIABILITY_STATE_UNAVAILABLE"
    assert send.await_count == 0 and not accounts(ledger)


@pytest.mark.parametrize("action, status", [("heuristic", 200), ("reject", 503)])
def test_shadow_classifier_degradation_is_operator_controlled(monkeypatch, ledger, tmp_path, action, status):
    app = setup(monkeypatch, ledger, tmp_path)
    send = AsyncMock(return_value=foreground())
    with TestClient(app) as client:
        app.state.degradation_policy = DegradationPolicy(id="fixture", classifier=action)
        app.state.shadow_enabled = True
        app.state.shadow_classifier = None
        monkeypatch.setattr(app.state.providers["openai"], "complete", send)
        result = client.post("/v1/completions", json=BODY)
    assert result.status_code == status
    assert send.await_count == int(status == 200)


def test_mandatory_dependencies_cannot_be_configured_to_fail_open():
    policy = DegradationPolicy(id="fixture")
    assert policy.resolve("prediction").action == "use_routing_policy"
    assert policy.resolve("publication").action == "keep_pending"
    for dependency in ("circuit", "ledger", "idempotency", "quality", "encryption"):
        assert policy.resolve(dependency).action == "reject"


@pytest.mark.live_service
def test_actual_shared_redis_only_with_authorized_disposable_url():
    import os
    from redis import Redis
    url = os.getenv("B17_TEST_REDIS_URL")
    if not url:
        pytest.skip("No authorized disposable Redis URL.")
    client = Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)
    namespace = "b17-" + uuid4().hex
    policy = POLICY.model_copy(update={"namespace": namespace})
    a, b = RedisCircuit(policy, client), RedisCircuit(policy, client)
    try:
        a.record(a.acquire(KEY), "failure")
        with pytest.raises(CircuitOpenError):
            b.acquire(KEY)
    finally:
        for key in client.scan_iter(f"llm-cost:circuit:v1:{namespace}:*"):
            client.delete(key)
        client.close()
