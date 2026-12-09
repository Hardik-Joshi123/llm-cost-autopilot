"""Fault observations at the real gateway and the offline Redis command boundary."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from sqlalchemy.exc import OperationalError

from llm_cost_router.benchmarking.circuit_fixture import SharedCircuitFixture
from llm_cost_router.benchmarking.intelligent import benchmark_policy
from llm_cost_router.benchmarking.metrics import Case, _latencies
from llm_cost_router.benchmarking.recovery import _binding, _cases, _sdk
from llm_cost_router.benchmarking.reliability import Fault, KEY, MODEL, _case, _invoke, _provider
from llm_cost_router.benchmarking.runner import _fixtures_for, isolated_gateway
from llm_cost_router.core.exceptions import CircuitOpenError, ReliabilityStateUnavailable
from llm_cost_router.reliability.degradation import DegradationPolicy
from llm_cost_router.reliability.policy import CircuitPolicy, ReliabilityPolicy
from llm_cost_router.reliability.redis_circuit import RedisCircuit
from llm_cost_router.reliability.runtime import Reliability
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.router import Router
from llm_cost_router.verification.policy import VerificationPolicy
from llm_cost_router.verification.recovery_policy import RecoveryPolicy

MANIFEST = ("optional-classifier", "required-classifier", "optional-prediction", "mandatory-threshold",
            "provider-failure", "local-circuit-open", "shared-store-failure", "ledger-unavailable", "mandatory-quality")


async def experiment(root: Path) -> dict:
    evidence = []
    policy = DegradationPolicy(id="offline-degradation")
    async with isolated_gateway(_fixtures_for({MODEL, "gpt-4o"}), 1, root) as (app, ledger):
        app.state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), MODEL)))
        app.state.offline_openai_client = app.state.providers["openai"]._client
        app.state.candidate_credentials = {"openai": True}
        for scenario in MANIFEST:
            resolved = policy.model_copy(update={"classifier": "reject"}) if scenario == "required-classifier" else policy
            app.state.degradation_policy = resolved
            app.state.routing_mode = "legacy"
            app.state.verification_mode = "off"
            app.state.shadow_enabled = scenario in ("optional-classifier", "required-classifier")
            app.state.shadow_classifier = None
            app.state.candidate_profile_mode = "shadow" if scenario == "optional-prediction" else "off"
            app.state.recovery_policy = None
            runtime = Reliability(ReliabilityPolicy(id="local", circuit=CircuitPolicy(enabled=True, failure_threshold=1)),
                                  origin="synthetic_fixture")
            app.state.reliability = runtime
            fault = Fault(scenario, ("server",) if scenario == "provider-failure" else ("success",))
            _provider(app, fault)
            case = _case(fault)

            def database_failure(*_args, **_kwargs):
                raise OperationalError(None, None, RuntimeError("Synthetic ledger failure"))

            if scenario == "mandatory-threshold":
                app.state.routing_mode = "intelligent"
                app.state.routing_policy = benchmark_policy("blocked-cold-start")
            if scenario == "local-circuit-open":
                runtime.circuit.record(runtime.circuit.acquire(KEY), "failure")
            if scenario == "mandatory-quality":
                sample = _cases(root)[0]
                case = Case(id=sample.case.id, task=sample.case.category, request=sample.case.request, answer=sample.original)
                app.state.verification_mode = "selective"
                app.state.verification_origin = "synthetic_fixture"
                app.state.verification_policy = VerificationPolicy(id="quality-hold", population="synthetic",
                                                                   default_scope="required", local_cases=(_binding(sample),))
                app.state.recovery_policy = RecoveryPolicy(id="quality-withhold", required=True, failure="withhold", stream="reject")
                app.state.offline_openai_client.chat.completions.create = _sdk((sample,))

            if scenario == "optional-prediction":
                with patch("llm_cost_router.api.routes._shadow_candidates", side_effect=ValueError("Synthetic prediction outage")):
                    row = await _invoke(app, ledger, case)
            elif scenario == "shared-store-failure":
                store = SharedCircuitFixture()
                store.offline = True
                app.state.reliability = Reliability(ReliabilityPolicy(id="shared", circuit=CircuitPolicy(
                    enabled=True, backend="redis", namespace="offline",
                )), redis_client=store, origin="synthetic_fixture")

                class Gateway:
                    state = app.state

                    async def __call__(self, scope, receive, send):
                        try:
                            await app(scope, receive, send)
                        finally:
                            store.offline = False

                row = await _invoke(Gateway(), ledger, case)
            elif scenario == "ledger-unavailable":
                with patch.object(ledger, "prepare_attempt", side_effect=database_failure):
                    row = await _invoke(app, ledger, case)
            else:
                row = await _invoke(app, ledger, case)
            evidence.append({**row, "scenario": scenario, "policy_fingerprint": resolved.fingerprint})
    timings = []
    for _ in range(100):
        mark = perf_counter()
        policy.resolve("prediction")
        timings.append((perf_counter()-mark)*1000)
    return {"version": "b17-degradation-v1", "manifest": MANIFEST, "sha256": sha256(json.dumps(MANIFEST).encode()).hexdigest(),
            "backend": "isolated SQLite and mock SDK", "cases": evidence,
            "metrics": {"requests": len(evidence), "sdk_invocations": sum(x["provider_invocations"] for x in evidence),
                        "answered": sum(x["output_observed"] for x in evidence), "policy_ms": _latencies(timings)}}


async def shared_experiment(_root: Path) -> dict:
    policy = CircuitPolicy(enabled=True, backend="redis", namespace="offline-shared", failure_threshold=1, cooldown_seconds=1)
    fixture = SharedCircuitFixture()
    a, b = RedisCircuit(policy, fixture), RedisCircuit(policy, fixture)
    stale = a.acquire(KEY)
    a.record(stale, "failure")
    cross_runtime = b.state(KEY)
    fixture.now = 1001

    def race(i):
        try:
            return (a if i % 2 == 0 else b).acquire(KEY)
        except CircuitOpenError:
            return None
    with ThreadPoolExecutor(max_workers=4) as pool:
        permits = [p for p in pool.map(race, range(12)) if p is not None]
    if len(permits) != 1:
        raise RuntimeError("The fixture did not enforce a sole trial.")
    a.record(stale, "success")
    active_after_stale = b.state(KEY)
    a.record(permits[0], "neutral")
    fixture.now += 1001
    fixture.dropped_reply = True
    ambiguous = False
    try:
        a.acquire(KEY)
    except ReliabilityStateUnavailable:
        ambiguous = True
    denied_after_ambiguous = race(1) is None
    fixture.now += 660001
    new = b.acquire(KEY)
    b.record(new, "success")
    manifest = ("cross-runtime-open", "concurrent-half-open", "stale-completion", "ambiguous-admission", "trial-expiry")
    return {"version": "b17-shared-circuit-contract-v1", "backend": "mock Redis command protocol, Lua not evaluated",
            "manifest": manifest, "sha256": sha256(json.dumps(manifest).encode()).hexdigest(),
            "metrics": {"cross_runtime_state": cross_runtime, "trial_admitted": len(permits), "trial_contenders": 12,
                        "state_after_stale": active_after_stale, "ambiguous_reply": ambiguous,
                        "followup_denied": denied_after_ambiguous, "state_after_trial_expiry": a.state(KEY),
                        "provider_invocations": 0}}
