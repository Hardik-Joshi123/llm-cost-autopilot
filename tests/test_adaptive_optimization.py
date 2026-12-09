"""Behavioral verification for bounded ranking, experiments and policy lifecycles."""

from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
import json
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from llm_cost_router import settings
from llm_cost_router.benchmarking import adaptive_optimization as fixtures
from llm_cost_router.benchmarking.adaptive_foundation import window
from llm_cost_router.benchmarking.intelligent import FIXTURE
from llm_cost_router.benchmarking.runner import _fixtures_for, isolated_gateway
from llm_cost_router.core.exceptions import ConfigurationError
from llm_cost_router.database.session import get_db_session
from llm_cost_router.learning.adaptation import AdaptivePolicy, Context, Evidence, blend, rerank
from llm_cost_router.learning.experiments import Experiment, ExperimentStore, choose
from llm_cost_router.learning.feedback import Scope
from llm_cost_router.learning.registry import Bundle, Operator, PolicyRegistry, RegistryConflict, deployments
from llm_cost_router.learning.runtime import AdaptiveRuntime, outcomes
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.router.ranking import rank_candidates
from test_gateway_ledger import setup as gateway_app
from test_intelligent_gateway import configure, request
from test_ledger_migrations import migrate


def experiment_registry(ledger):
    scope = Scope(deployment="unit-adaptive")
    baseline = fixtures.baseline_policy()
    return PolicyRegistry(ledger.sessions, scope, baseline, MODEL_REGISTRY), Operator(scope=scope, identity="trusted-operator")


def approved(registry, operator, name, *, parent=None):
    bundle = Bundle(scope=registry.scope, routing=registry.baseline.model_copy(update={"id": name}),
                    deployments=deployments(registry.baseline, MODEL_REGISTRY))
    version = registry.register(operator, bundle, parent=parent)
    registry.approve(operator, version, *fixtures.approval(registry, bundle), reason="review")
    return version


def test_bounded_arithmetic_and_incompatible_policy_rejected():
    arithmetic = fixtures.arithmetic()
    assert arithmetic["a"] == (Decimal(".052"), Decimal(".832"))
    assert arithmetic["b"] == (Decimal("-.052"), Decimal(".798"))
    selected = AdaptivePolicy(id="policy", scope="operator", metric=fixtures.METRIC, maximum_adjustment=Decimal(".025"))
    assert blend(Decimal(".9"), Decimal("0"), selected, baseline_quality=Decimal(".8"),
                 quality_share=Decimal(".7")) == (Decimal("-.025"), Decimal(".875"))
    assert blend(Decimal(".9"), Decimal(".82"), selected, baseline_quality=Decimal(".8"),
                 quality_share=Decimal(".5")) == (Decimal(".004"), Decimal(".904"))
    with pytest.raises(ValueError):
        AdaptivePolicy(id="policy", scope="operator", metric=fixtures.METRIC, weight=Decimal(".51"))
    with pytest.raises(ValueError):
        AdaptivePolicy(id="policy", scope="operator", metric=fixtures.METRIC, minimum=10)
    with pytest.raises(ValueError):
        AdaptivePolicy(id="policy", scope="operator", metric=fixtures.METRIC, provenance="synthetic")
    with pytest.raises(ValueError):
        blend(Decimal(".9"), Decimal("NaN"), selected, baseline_quality=Decimal(".8"), quality_share=Decimal(".7"))


def test_exact_exploration_fraction_and_single_or_empty_actions():
    actions = tuple(map(fixtures.selection, (fixtures.CHEAP, fixtures.LARGE, "claude-haiku-4-5")))
    exploitation = choose(actions[0], actions, 1000, draw=lambda n: 0)
    exploration = choose(actions[0], actions, 1000, draw=lambda n: n - 1)
    assert exploitation is not None and exploration is not None
    assert exploitation.selected == actions[0] and not exploitation.explored
    assert exploration.selected == actions[-1] and exploration.explored
    assert [Fraction(p.numerator, p.denominator) for p in exploration.probabilities] == [Fraction(14, 15), Fraction(1, 30), Fraction(1, 30)]
    single = choose(actions[0], actions[:1], 1000)
    assert single and single.propensity.numerator == single.propensity.denominator == 1
    assert choose(actions[0], (), 1000) is None
    with pytest.raises(ValueError):
        choose(actions[0], actions[1:], 1000)
    assert choose(actions[0], actions, 0).probabilities[1].numerator == 0


def test_scope_and_policy_cas_and_rollback_history(ledger):
    registry, operator = experiment_registry(ledger)
    first = approved(registry, operator, "initial")
    registry.transition(operator, first, expected_revision=0, reason="baseline")
    second, third = [approved(registry, operator, name, parent=first) for name in ("candidate", "other")]
    with pytest.raises(RegistryConflict, match="previously active"):
        registry.transition(operator, second, expected_revision=1, reason="incident", action="rollback")

    def activate(new):
        try:
            return registry.transition(operator, new, expected_revision=1, reason="review")
        except RegistryConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        active = [x for x in pool.map(activate, (second, third)) if x is not None]
    assert len(active) == 1 and registry.resolve() == active[0]
    assert registry.transition(operator, first, expected_revision=2, reason="incident", action="rollback").id == first
    assert [x["action"] for x in registry.history()] == ["rollback", "activate", "activate"]
    other = PolicyRegistry(ledger.sessions, Scope(deployment="private-peer"), registry.baseline, MODEL_REGISTRY)
    with pytest.raises(RegistryConflict):
        other.inspect(first)


def test_policy_fingerprint_and_bound_approval(ledger):
    registry, operator = experiment_registry(ledger)
    original = fixtures.baseline_policy()
    bundle = Bundle(scope=registry.scope, routing=original, deployments=deployments(original, MODEL_REGISTRY))
    permuted = bundle.model_copy(update={"deployments": tuple(reversed(bundle.deployments))})
    assert bundle.fingerprint == permuted.fingerprint
    identity = registry.register(operator, bundle)
    assert registry.register(operator, permuted) == identity
    with pytest.raises(RegistryConflict, match="explicit approval"):
        registry.transition(operator, identity, expected_revision=0, reason="baseline")
    proof, data = fixtures.approval(registry, bundle)
    with pytest.raises(RegistryConflict, match="checksum"):
        registry.approve(operator, identity, proof, data+b" ", reason="review")
    with pytest.raises(RegistryConflict, match="contents"):
        registry.approve(operator, identity, proof.model_copy(update={"dataset": "different-fixture"}), data, reason="review")
    registry.approve(operator, identity, proof, data, reason="review")
    assert registry.transition(operator, identity, expected_revision=0, reason="baseline").bundle.fingerprint == bundle.fingerprint


def test_policy_migration_preserves_populated_evidence_on_refused_downgrade(ledger):
    registry, operator = experiment_registry(ledger)
    registered = approved(registry, operator, "policy")
    with ledger.sessions() as session:
        engine = session.get_bind()
    with pytest.raises(RuntimeError, match="cannot preserve"):
        migrate(engine, "010_learning_evidence", downgrade=True)
    assert registry.inspect(registered).routing.id == "policy"


def test_controlled_scope_authority_caps_limits_and_stop(ledger):
    registry, operator = experiment_registry(ledger)
    control = approved(registry, operator, "control")
    candidate = approved(registry, operator, "candidate")
    active = registry.transition(operator, control, expected_revision=0, reason="baseline")
    definition = Experiment(id=uuid4(), scope=operator.scope, name="controlled", control=control, candidate=candidate,
                            mode="controlled", epsilon_bps=1000, maximum_hold_usd=Decimal(".02"),
                            maximum_assignments=1, tasks=("question_answering",), aliases=(fixtures.CHEAP,))
    live = ExperimentStore(registry)
    live.register(operator, definition)
    with pytest.raises(RegistryConflict, match="disabled"):
        live.start(operator, definition.id)
    synthetic = ExperimentStore(registry, synthetic_execution=True)
    synthetic.start(operator, definition.id)
    snap = synthetic.resolve(definition.id, active, datetime.now(UTC))
    assert snap is not None
    assert synthetic.resolve(definition.id, active, datetime.now(UTC) + timedelta(days=1)) is None

    def reserve(_):
        with get_db_session(ledger.sessions) as session:
            return synthetic.reserve(session, snap, datetime.now(UTC))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = tuple(pool.map(reserve, (0, 1)))
    assert results.count(True) == 1 and synthetic.inspect(definition.id)["assigned"] == 1
    synthetic.stop(operator, definition.id)
    assert synthetic.resolve(definition.id, active, datetime.now(UTC)) is None


@pytest.mark.parametrize("mode", ["offline","disabled"])
def test_disabled_or_offline_experiments_cannot_start(ledger, mode):
    registry, operator = experiment_registry(ledger)
    first = approved(registry, operator, "first")
    second = approved(registry, operator, "second")
    definition = Experiment(id=uuid4(), name="static", scope=operator.scope, control=first, candidate=second, mode=mode)
    store = ExperimentStore(registry, synthetic_execution=True)
    store.register(operator, definition)
    with pytest.raises(RegistryConflict):
        store.start(operator, definition.id)


@pytest.mark.asyncio
async def test_synthetic_rank_held_out_evidence_gaps_and_mandatory_financial_constraints():
    result = await fixtures.ranking(settings.PROJECT_ROOT)
    assert result["metrics"]["workload"] == 30 and result["metrics"]["matched"] == 28
    assert result["metrics"]["sdk_calls"] == 0
    assert result["restrictions"]["mandatory_quality"].alias == fixtures.LARGE
    assert result["restrictions"]["financial"].alias == fixtures.LARGE
    assert result["decisions"][0]["adaptive"].selected.alias == fixtures.CHEAP
    assert all(d.measured == 23 and d.stale == 1 and d.known_cost == 0 for d in result["decisions"][0]["adjustments"])


@pytest.mark.asyncio
async def test_actual_shadow_computes_both_actions_and_executes_only_one():
    result = await fixtures.shadow(settings.PROJECT_ROOT)
    assert result["metrics"]["sdk_calls"] == 2
    assert all(row["trace"]["shadow"] and row["trace"]["assignment"] is None for row in result["cases"])


@pytest.mark.asyncio
async def test_prospective_propensity_replay_financial_race_and_stop():
    result = await fixtures.contextual(settings.PROJECT_ROOT)
    assert result["metrics"]["population"] == 240
    assert result["asgi"][2]["error"] == "BUDGET_CAPACITY_UNAVAILABLE"
    assert result["metrics"]["sdk_calls"] == 1
    assert sum(row["delivery"] == "json_sent" for row in result["outcomes"]) == 1


@pytest.mark.asyncio
async def test_actual_policy_switch_and_rollback_preserve_inflight_snapshot():
    result = await fixtures.lifecycle(settings.PROJECT_ROOT)
    assert len(result["rejections"]) == 3
    assert [row["action"] for row in result["activation_history"]] == ["rollback","activate","activate"]


@pytest.mark.asyncio
async def test_cold_start_missing_evidence_stream_and_unverified_provenance():
    async with isolated_gateway(_fixtures_for(set(FIXTURE)), 2, settings.PROJECT_ROOT) as (app, ledger):
        store, registry, operator = fixtures.setup(app, ledger)
        version, bundle = fixtures.register(registry, operator, defaultdict(list), adaptive=True)
        registry.transition(operator, version, expected_revision=0, reason="baseline")
        runtime = AdaptiveRuntime(registry, store, synthetic=True)
        app.state.adaptive_runtime = runtime
        row = await fixtures.invoke(app, fixtures.body(stream=True), tag="stream-cold-start")
        assert row["status"] == 200 and row["stream_terminal"] and row["sdk_calls"] == 1
        assert not row["trace"]["assignment"] and all(item["adjustment"] == "0" for item in row["trace"]["adjustments"])
        ctx = Context(cutoff=datetime.now(UTC), task="question_answering", complexity="low", mode="unary")
        profiles = fixtures.profile(app, fixtures.body(), registry.baseline, ctx.cutoff)
        rank = rank_candidates(profiles, registry.baseline, mode="unary", legacy=fixtures.selection(fixtures.CHEAP),
                               experimental_synthetic=True)
        with pytest.raises(ValueError, match="provenance"):
            rerank(rank, bundle.adaptive, ctx, Evidence((), "synthetic"))
        strict = bundle.adaptive.model_copy(update={"missing": "require_evidence"})
        unavailable, _ = rerank(rank, strict, ctx, Evidence((), "live", available=False))
        assert unavailable.selected is None and unavailable.reason_codes == ("adaptive_evidence_required",)
        assert outcomes(runtime, uuid4(), window()) == ()


def test_versioned_application_startup_requires_scope_and_compatible_policy(monkeypatch, ledger, tmp_path):
    monkeypatch.setattr(settings._settings, "versioned_routing_enabled", True)
    app = gateway_app(monkeypatch, ledger, tmp_path)
    with pytest.raises(ConfigurationError, match="intelligent mode"), TestClient(app):
        pass


def test_configured_versioned_application_resolves_approved_version_at_startup(monkeypatch, ledger, tmp_path):
    registry, operator = experiment_registry(ledger)
    version = approved(registry, operator, "approved-startup")
    registry.transition(operator, version, expected_revision=0, reason="baseline")
    configuration = tmp_path / "routing-policy.json"
    configuration.write_text(json.dumps({
        "version": "routing-policy-document-v1", "active_policy": registry.baseline.id,
        "policies": [registry.baseline.model_dump(mode="json")],
    }), encoding="utf8")
    monkeypatch.setattr(settings._settings, "versioned_routing_enabled", True)
    monkeypatch.setattr(settings._settings, "routing_mode", "intelligent")
    monkeypatch.setattr(settings._settings, "routing_policy_file", configuration)
    monkeypatch.setattr(settings._settings, "learning_scope", registry.scope.deployment)
    app = gateway_app(monkeypatch, ledger, tmp_path)
    with TestClient(app) as client:
        assert app.state.adaptive_runtime.snapshot().policy.id == version
        configure(app, "intelligent", "quality-first")
        active_runtime = app.state.adaptive_runtime
        active_learning = app.state.learning
        fixtures.setup(app, ledger)
        app.state.adaptive_runtime = active_runtime
        app.state.learning = active_learning
        returned, probe = request(client)
        assert returned.status_code == 200 and probe.calls == 1
        assert returned.json()["model"] == fixtures.LARGE
