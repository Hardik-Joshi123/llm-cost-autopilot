import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from llm_cost_router.core.exceptions import (
    CircuitOpenError, ExecutionDeadlineExceeded, LedgerUnavailableError, ProviderAuthenticationError,
    ProviderExecutionError, ProviderInvalidRequestError, ProviderRateLimitError, ProviderRequestError,
    ProviderTimeoutError, ReliabilityStateUnavailable, UnsupportedCapabilityError,
)
from llm_cost_router.providers import AnthropicAdapter, GeminiAdapter, OllamaAdapter, OpenAIAdapter
from llm_cost_router.reliability.circuit import CircuitBreaker
from llm_cost_router.reliability.deadline import Deadline
from llm_cost_router.reliability.health import HealthMonitor
from llm_cost_router.reliability.policy import CircuitPolicy, ReliabilityPolicy, RetryPolicy, load_policy
from llm_cost_router.reliability.retry import classify, parse_retry_after, retry_step
from llm_cost_router.reliability.runtime import probe_metadata


class Clock:
    value = 0.0

    def __call__(self):
        return self.value


def test_deadline_and_child_share_original_monotonic_limit():
    clock = Clock()
    parent = Deadline.after(4, clock)
    clock.value = 1
    assert parent.remaining() == 3
    assert parent.child(5, "attempt") is parent
    assert parent.child(1, "attempt").remaining() == 1
    clock.value = 5
    assert parent.remaining() == 0
    with pytest.raises(ExecutionDeadlineExceeded):
        parent.require()


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), 601, True])
def test_invalid_operator_duration(value):
    with pytest.raises(ValidationError):
        ReliabilityPolicy(id="invalid", attempt_seconds=value)


@pytest.mark.parametrize("kwargs", [{"max_attempts": 4}, {"max_attempts": 0}, {"max_wait_seconds": 0.1}, {"multiplier": 5}])
def test_invalid_retry_configuration(kwargs):
    with pytest.raises(ValidationError):
        RetryPolicy(**kwargs)


def test_policy_load_is_validated_and_has_stable_fingerprint(tmp_path):
    file = tmp_path / "operator.json"
    file.write_text('{"id":"operator","attempt_seconds":10}', encoding="utf8")
    assert load_policy(file).fingerprint == ReliabilityPolicy(id="operator", attempt_seconds=10).fingerprint
    file.write_text('{"id":"operator","id":"override"}', encoding="utf8")
    with pytest.raises(ValueError):
        load_policy(file)


@pytest.mark.parametrize(("error", "kind", "dispatch"), [
    (ProviderRequestError("private", transport_failure=True), "connection", "possible_dispatch"),
    (ProviderRateLimitError("private", upstream_status=429), "rate_limited", "upstream_rejected"),
    (ProviderRateLimitError("private"), "rate_limited", "possible_dispatch"),
    (ProviderExecutionError("private", upstream_status=500), "server_error", "possible_dispatch"),
    (ProviderTimeoutError("private"), "timeout", "possible_dispatch"),
    (ProviderAuthenticationError("private", upstream_status=401), "authentication", "upstream_rejected"),
    (ProviderInvalidRequestError("private"), "excluded", "excluded"),
    (UnsupportedCapabilityError("private"), "excluded", "excluded"),
    (LedgerUnavailableError("private"), "excluded", "excluded"),
    (CircuitOpenError("private"), "excluded", "excluded"),
    (ExecutionDeadlineExceeded("foreground"), "excluded", "excluded"),
    (asyncio.CancelledError(), "excluded", "excluded"),
    (ProviderExecutionError("malformed"), "excluded", "excluded"),
])
def test_classification_uses_trusted_fields(error, kind, dispatch):
    failure = classify(error)
    assert (failure.kind, failure.dispatch) == (kind, dispatch)
    assert "private" not in repr(failure)


def test_retry_after_and_full_jitter_are_deadline_bounded():
    now = datetime(2026, 12, 4, tzinfo=UTC)
    assert parse_retry_after("Fri, 04 Dec 2026 00:00:04 GMT", now) == 4
    assert parse_retry_after("Fri, 04 Dec 2026 00:00:00 GMT", now) == 0
    for value in ("-1", "0.1", "garbage", None):
        assert parse_retry_after(value, now) is None
    policy = RetryPolicy(max_attempts=3, base_seconds=2, max_wait_seconds=3)
    identity = uuid4()
    rate = classify(ProviderRateLimitError("private", upstream_status=429))
    assert retry_step(policy, identity, rate, 1, 10, draw=lambda: .5).delay_seconds == 1
    assert retry_step(policy, identity, rate, 2, 10, draw=lambda: .5).delay_seconds == 1.5
    wait = classify(ProviderRateLimitError("private", upstream_status=429, retry_after=3))
    assert retry_step(policy, identity, wait, 2, 10, draw=lambda: 0).delay_seconds == 3
    assert retry_step(policy, identity, wait, 2, 3).reason == "delay_exceeds_allowance"
    assert retry_step(policy, identity, wait, 3, 10).reason == "attempt_limit"
    fault = classify(ProviderRequestError("private", transport_failure=True))
    assert retry_step(policy, identity, fault, 1, 10).reason == "ambiguous_dispatch_denied"


@pytest.mark.asyncio
async def test_deadline_cancels_work_without_cancelling_the_caller():
    with pytest.raises(ExecutionDeadlineExceeded):
        await Deadline.after(.01).run(lambda: asyncio.sleep(10))
    task = asyncio.create_task(Deadline.after(1).run(lambda: asyncio.sleep(10)))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_circuit_admission_and_stale_signals():
    clock = Clock()
    circuit = CircuitBreaker(CircuitPolicy(enabled=True, cooldown_seconds=3, failure_threshold=2), clock=clock)
    provider = ("openai", "mini")
    p, q, stale = [circuit.acquire(provider) for _ in range(3)]
    circuit.record(p, "failure")
    circuit.record(q, "neutral")
    assert circuit.state(provider) == "closed"
    circuit.record(circuit.acquire(provider), "failure")
    circuit.record(stale, "success")
    assert circuit.state(provider) == "open"
    assert circuit.state(("openai", "max")) == "closed"
    with pytest.raises(CircuitOpenError):
        circuit.acquire(provider)
    clock.value = 3
    assert circuit.state(provider) == "half_open"

    def trial(_):
        try:
            return circuit.acquire(provider)
        except CircuitOpenError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        allowed = [item for item in pool.map(trial, range(24)) if item]
    assert len(allowed) == 1 and allowed[0].trial
    circuit.record(allowed[0], "neutral")
    assert circuit.state(provider) == "open"
    clock.value = 6
    circuit.record(circuit.acquire(provider), "failure")
    assert circuit.state(provider) == "open"
    clock.value = 9
    circuit.record(circuit.acquire(provider), "success")
    assert circuit.state(provider) == "closed"


def test_local_store_has_a_capacity_and_rejects_when_all_slots_are_protected():
    circuit = CircuitBreaker(CircuitPolicy(enabled=True, failure_threshold=1), capacity=1)
    circuit.record(circuit.acquire(("openai", "mini")), "failure")
    with pytest.raises(ReliabilityStateUnavailable):
        circuit.acquire(("openai", "max"))


def test_health_observations_are_bounded_deduplicated_and_distinguish_expiry():
    clock = Clock()
    health = HealthMonitor(2, 5, clock=clock)
    key = ("openai", "mini")
    def view():
        return health.snapshot(key, adapter=True, credential=True, circuit="closed")
    assert view().status == "unknown"
    assert health.snapshot(key, adapter=False, credential=None, circuit="closed").status == "misconfigured"
    attempt = uuid4()
    for _ in range(2):
        health.observe(key, attempt, "success", "synthetic_fixture", "mini", 9.0)
    assert view().status == "healthy" and view().successes == 1 and view().last_success
    health.observe(key, uuid4(), "rate_limited", "synthetic_fixture", None, 10.0)
    assert view().status == "rate_limited" and view().failures == 0
    for _ in range(40):
        health.observe(key, uuid4(), "timeout", "synthetic_fixture", None, None)
    quote = view()
    assert quote.status == "unavailable" and quote.failures == 32 and quote.latest and quote.latest.origin == "synthetic_fixture"
    clock.value = 2
    assert view().status == "stale" and view().failures == 0
    clock.value = 5
    assert view().status == "unknown"


@pytest.mark.asyncio
async def test_metadata_probe_is_explicit_and_bounded(monkeypatch):
    adapter = OllamaAdapter()
    check = AsyncMock(return_value=True)
    complete = AsyncMock()
    monkeypatch.setattr(adapter, "check_health", check)
    monkeypatch.setattr(adapter, "complete", complete)
    assert await probe_metadata(GeminiAdapter()) == "unsupported"
    assert await probe_metadata(adapter) == "metadata_reachable"
    assert check.await_count == 1 and complete.await_count == 0
    monkeypatch.setattr(adapter, "check_health", lambda: asyncio.sleep(10))
    assert await probe_metadata(adapter, .01) == "timeout"


@pytest.mark.parametrize("adapter", [OpenAIAdapter, AnthropicAdapter, GeminiAdapter, OllamaAdapter])
def test_only_owned_transport_is_eligible_for_automatic_retry(adapter):
    assert adapter().supports_accounted_retry
    assert not adapter(client=AsyncMock()).supports_accounted_retry


def test_arithmetic_retains_unknown_charge_and_invocation_denominators():
    from decimal import Decimal

    initial, retries, retry_success = 100, 20, 15
    assert (initial + retries, initial - retries + retry_success, retries - retry_success) == (120, 95, 5)
    charges = [Decimal(".001")] * initial + [Decimal(".002")] * retries
    assert sum(charges) == Decimal(".140")
    charges[0] = None
    assert sum(amount for amount in charges if amount is not None) == Decimal(".139")
    assert not all(amount is not None for amount in charges)
