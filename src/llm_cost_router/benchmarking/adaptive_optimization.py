"""Disposable model-selection, randomized assignment and policy lifecycle workloads."""

import asyncio
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter
from uuid import UUID, uuid4

import httpx
from sqlalchemy import select, update

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.benchmarking import budgets
from llm_cost_router.benchmarking.adaptive_foundation import _assessment, _next_clock_tick, window
from llm_cost_router.benchmarking.budget_management import attach
from llm_cost_router.benchmarking.fixtures import Probe, invocation
from llm_cost_router.benchmarking.intelligent import FIXTURE, benchmark_policy, synthetic_history
from llm_cost_router.benchmarking.metrics import Case, _latencies
from llm_cost_router.benchmarking.runner import _fixtures_for, isolated_gateway
from llm_cost_router.classifier.analysis import analyze_request
from llm_cost_router.core.request_context import RequestContext
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.cost.money import sum_known_amounts
from llm_cost_router.database.adaptive_models import AdaptiveDecisionRecord
from llm_cost_router.database.ledger_models import ProviderCall
from llm_cost_router.evaluation.contracts import EvaluationSummary, MetricResult, Versioned
from llm_cost_router.learning.adaptation import AdaptivePolicy, BinaryMetric, Context, blend, fingerprint, rerank, retrieve
from llm_cost_router.learning.experiments import Experiment, choose
from llm_cost_router.learning.feedback import LearningStore, Scope
from llm_cost_router.learning.registry import Bundle, EvaluationEvidence, Operator, PolicyRegistry, RegistryConflict, deployments
from llm_cost_router.learning.runtime import AdaptiveRuntime, DecisionTrace, outcomes
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.decision import make_decision
from llm_cost_router.router.eligibility import ModelIdentity
from llm_cost_router.router.policy import RoutingPolicy, Weights
from llm_cost_router.router.prediction_evidence import EvidenceBook, QualityObservation
from llm_cost_router.router.profiles import adapter_declarations, profile_candidates
from llm_cost_router.router.ranking import Selection, rank_candidates
from llm_cost_router.router.router import Router

MODES = ("ranking", "contextual", "shadow", "lifecycle")
CHEAP, LARGE = "gpt-4o-mini", "gpt-4o"
ALIASES = (CHEAP, LARGE)
SCOPE = Scope(deployment="b21-offline")
METRIC = BinaryMetric(metric="exact/1", evaluator="fixture-evaluator/1", rubric="b21-rubric/1",
                      reference="b21-evidence/1", population="fixture_suite")
PROMPTS = (
    "What is the capital of France?",
    "Summarize this text: The river flows through three towns before it reaches the sea.",
)


def body(index=0, *, stream=False):
    return CompletionRequest(prompt=PROMPTS[index], stream=stream, system_instruction="Use plain text.")


def baseline_policy() -> RoutingPolicy:
    return benchmark_policy("quality-first").model_copy(update={"allow": ALIASES, "min_quality": Decimal(".60"),
                                                               "quality_method": METRIC.prediction_method})


def selection(alias: str) -> Selection:
    return Selection(alias=alias, identity=ModelIdentity.from_model(MODEL_REGISTRY[alias]))


def setup(app, ledger, *, guarded=False):
    policy = baseline_policy()
    store = LearningStore(ledger.sessions, SCOPE, origin="synthetic")
    state = app.state
    state.learning, state.routing_policy, state.routing_mode = store, policy, "intelligent"
    state.experimental_routing_evidence = True
    baseline_history = synthetic_history(state.pricing_config, datetime.now(UTC))
    state.candidate_history = EvidenceBook(baseline_history.model_copy(update={"records": tuple(
        row.model_copy(update={"method": METRIC.prediction_method}) if isinstance(row, QualityObservation) else row
        for row in baseline_history.records
    )}))
    state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), CHEAP)))
    state.verification_origin = "synthetic_fixture"
    state.verification_mode = "off"
    state.candidate_credentials = dict.fromkeys(state.providers, True)
    financial = None
    if guarded:
        repo, _, period = budgets.setup(ledger, "b21-offline", "10")
        attach(repo, aware=True)
        ledger.budgets = repo
        financial = repo.policy.fingerprint
        state.b21_period = period
    registry = PolicyRegistry(ledger.sessions, SCOPE, policy, MODEL_REGISTRY, finance=financial, synthetic_only=True)
    operator = Operator(scope=SCOPE, identity="fixture-operator")
    return store, registry, operator


def profile(app, request, policy, at):
    analysis = analyze_request(request)
    return profile_candidates(
        request, analysis.features, MODEL_REGISTRY, adapter_declarations(app.state.providers),
        pricing=app.state.pricing_config, prices=app.state.pricing_registry, history=app.state.candidate_history,
        credentials=app.state.candidate_credentials, at=at, task=analysis.task.primary, quality_method=policy.quality_method,
    )


def approval(registry: PolicyRegistry, bundle: Bundle) -> tuple[EvaluationEvidence, bytes]:
    draft = EvaluationEvidence(
        policy=bundle.fingerprint, baseline=registry.baseline.fingerprint, dataset="b21-configuration-fixture",
        dataset_sha256=sha256(b"b21-configuration-fixture-v1").hexdigest(), artifact_sha256="0"*64,
        method="configuration_fixture", origin="synthetic", workload=1, supported=1, complete_cost=0,
        evaluated_quality=0, constraint_violations=0, evaluated_at=datetime.now(UTC),
    )
    artifact = json.dumps({"approval_evidence": draft.model_dump(mode="json", exclude={"artifact_sha256"})},
                          sort_keys=True).encode()
    return draft.model_copy(update={"artifact_sha256": sha256(artifact).hexdigest()}), artifact


def register(registry, operator, samples, *, adaptive=False, choose_cost=False, parent=None):
    policy = registry.baseline
    if choose_cost:
        policy = policy.model_copy(update={"id": "candidate-cost", "weights": Weights(cost=Decimal(100), quality=Decimal(1))})
    bundle = Bundle(scope=registry.scope, routing=policy, deployments=deployments(policy, MODEL_REGISTRY),
                    finance=registry.finance,
                    adaptive=AdaptivePolicy(id="b21-fixture-ranking", scope=SCOPE.deployment, metric=METRIC,
                                            weight=Decimal(".5"), maximum_adjustment=Decimal(".2")) if adaptive else None)
    identity = budgets.timed(samples["registration"], registry.register, operator, bundle, parent=parent)
    evidence, artifact = approval(registry, bundle)
    registry.approve(operator, identity, evidence, artifact, reason="review")
    return identity, bundle


def label(correct: bool, at: datetime, *, compatible=True) -> EvaluationSummary:
    value = Decimal(int(correct))
    return EvaluationSummary(
        id=uuid4().hex, case_id="fixture-case", category="question_answering", category_source="author", language="en",
        evaluator=Versioned(id="fixture-evaluator" if compatible else "other-evaluator"),
        dataset=Versioned(id="b21-evidence"), rubric=Versioned(id="b21-rubric"), status="evaluated", reference="provided",
        reference_type="text", outcome="completed",
        metrics=(MetricResult(metric=Versioned(id="exact"), status="evaluated", unit="binary", normalization={"version": "unicode-nfc-v1"},
                              score=value, passed=correct, raw_value=value, direction="higher"),),
        requested=1, evaluated=1, limitations=(), provenance="synthetic_fixture", population="fixture_suite",
        mode="unary", observed_at=at,
    )


def seed(app, fixture, policy, *, count=24):
    """Write independently labeled synthetic outcomes to the disposable B20 ledger."""
    store = app.state.learning
    ledger = ProviderCallLedger(fixture.sessions)
    now = datetime.now(UTC)
    cases = []
    for group in (0, 1):
        request = body(group)
        analysis = analyze_request(request)
        for alias in ALIASES:
            historical = policy.model_copy(update={"allow": (alias,)})
            profiles = profile(app, request, historical, now)
            selected = selection(alias)
            ranking = rank_candidates(profiles, historical, mode="unary", legacy=selected, experimental_synthetic=True)
            assert ranking.selected == selected
            for index in range(count + 2):
                old = now - timedelta(days=21 if index == count else 2, seconds=index)
                authority = LearningStore(store.sessions, store.scope,
                                          origin="unverified" if index == count + 1 else "synthetic", clock=lambda: old)
                correlation = RequestContext(request_id=uuid4().hex, trace_id=uuid4().hex)
                parent = ledger.create_request(correlation.request_id, correlation.trace_id)
                authority.enroll(parent, mode="unary", task=analysis.task.primary, complexity=analysis.complexity.level)
                decision = make_decision("intelligent", correlation, selected, ranking, feature_schema=profiles.feature_schema,
                                         profile_version=profiles.version).model_copy(update={"at": old})
                attempt = ledger.prepare_attempt(parent, purpose="original", provider="openai", requested_model=alias, decision=decision)
                ledger.mark_dispatched(attempt, old)
                ledger.finalize(attempt, AttemptEvidence(status="completed", outcome="completed", received_response=True,
                                                        reported_model=alias, latency_ms=300 + group * 300))
                with ledger.sessions.begin() as session:
                    session.execute(update(ProviderCall).where(ProviderCall.id == attempt).values(created_at=old, finalized_at=old))
                ledger.close_foreground(parent, None, expects_verification=False)
                authority.receipt(parent, attempt, complete=True, delivery="json_sent", partial=False,
                                  decision=decision.bind(parent, attempt), financial_denial=None)
                good = (alias == CHEAP if group == 0 else alias == LARGE)
                correct = index % 13 != 0 if good else index % 4 == 0
                evaluated = _assessment(parent, attempt, label(correct, old, compatible=index != count - 1),
                                         "passed" if correct else "failed").model_copy(update={"at": old})
                authority.assessment(evaluated)
                cases.append({"case": f"history-{group}-{alias}-{index}", "attempt": attempt, "parent": parent,
                              "origin": authority.origin, "available_at": old, "correct": correct})
    return cases


async def invoke(app, req, *, tag="case", headers=None):
    probe = Probe(Case(id=tag, task="fixture", request=req, answer="Synthetic completion."))
    ref = invocation.set(probe)
    start = perf_counter()
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            result = await client.post("/v1/completions", json=req.model_dump(mode="json"), headers=headers)
    finally:
        invocation.reset(ref)
    packet = {} if req.stream else result.json()
    if probe.accounting_id is None and not req.stream:
        accounting = (packet.get("financial") or {}).get("request_accounting")
        if accounting:
            probe.accounting_id = UUID(accounting["accounting_id"])
    trace = None
    if probe.accounting_id:
        with app.state.provider_ledger.sessions() as session:
            row = session.scalar(select(AdaptiveDecisionRecord).where(AdaptiveDecisionRecord.request_id == probe.accounting_id))
            if row:
                trace = DecisionTrace.model_validate(row.payload).model_dump(mode="json")
    return {"request": probe.accounting_id, "status": result.status_code, "model": packet.get("model"),
            "stream_terminal": req.stream and "event: final" in result.text, "sdk_calls": probe.calls,
            "trace": trace, "replay": result.headers.get("idempotency-replayed") == "true",
            "error": packet.get("error_code"), "ms": (perf_counter() - start) * 1000}


async def ranking(root: Path) -> dict:
    samples: dict[str, list[float | None]] = defaultdict(list)
    async with isolated_gateway(_fixtures_for(set(FIXTURE)), 2, root) as (app, ledger):
        store, registry, operator = setup(app, ledger)
        _, bundle = register(registry, operator, samples, adaptive=True)
        evidence_cases = seed(app, ledger, registry.baseline)
        policy = bundle.adaptive
        assert policy is not None
        cutoff = datetime.now(UTC)
        frozen = []
        fixture_rows = []
        for group in (0, 1):
            req = body(group)
            analysis = analyze_request(req)
            context = Context(cutoff=cutoff, task=analysis.task.primary, complexity=analysis.complexity.level, mode="unary")
            profiles = profile(app, req, registry.baseline, cutoff)
            baseline = budgets.timed(samples["baseline_ranking"], rank_candidates, profiles, registry.baseline, mode="unary",
                                     legacy=selection(CHEAP), experimental_synthetic=True)
            evidence = budgets.timed(samples["bounded_history"], retrieve, store, policy, context, synthetic=True)
            ranked, traces = budgets.timed(samples["adaptive_scoring"], rerank, baseline, policy, context, evidence,
                                           experimental_synthetic=True)
            assert ranked.selected is not None and baseline.selected is not None
            frozen.append((baseline, ranked, context, evidence, traces))
            for index in range(15):
                # Held-out costs and correctness are fixed independently of
                # either policy and become available only after the cutoff.
                labels = {a: {"correct": (index * 7 + group + j) % (4 + j) != 0,
                              "usd": Decimal(16 + j * 7 + (index % 3)).scaleb(-5) if index != 3 else None,
                              "status": "delivered", "latency_ms": 490 + group * 40 + j * 35,
                              "available_at": cutoff + timedelta(hours=1)} for j, a in enumerate(ALIASES)}
                fixture_rows.append({"id": f"held-out-{group}-{index}", "task": context.task, "labels": labels,
                                     "baseline": baseline.selected.alias, "adaptive": ranked.selected.alias})
        assert frozen[0][0].selected != frozen[0][1].selected
        assert frozen[1][0].selected == frozen[1][1].selected
        baseline, _, context, evidence, _ = frozen[0]
        cold, cold_rows = rerank(baseline, policy, context.model_copy(update={"task": "translation"}), evidence,
                                 experimental_synthetic=True)
        assert cold.selected == baseline.selected and all(x.measured == 0 for x in cold_rows)
        early = context.model_copy(update={"cutoff": context.cutoff - timedelta(days=3)})
        earlier_history = retrieve(store, policy, early, synthetic=True)
        _, too_early = rerank(baseline, policy, early, earlier_history, experimental_synthetic=True)
        assert all(x.measured == 0 for x in too_early)
        strict = registry.baseline.model_copy(update={"min_quality": Decimal(".80")})
        mandatory = rank_candidates(profile(app, body(), strict, cutoff), strict, mode="unary", legacy=selection(CHEAP),
                                    experimental_synthetic=True)
        protected, _ = rerank(mandatory, policy, context, evidence, experimental_synthetic=True)
        assert protected.selected is not None and protected.selected.alias == LARGE
        stream_profiles = profile(app, body(stream=True), registry.baseline, cutoff)
        stream = rank_candidates(stream_profiles, registry.baseline, mode="stream", legacy=selection(CHEAP),
                                 experimental_synthetic=True)
        guarded, _ = rerank(rank_candidates(profile(app, body(), registry.baseline, cutoff), registry.baseline,
            mode="unary", legacy=selection(CHEAP), experimental_synthetic=True, financial_filter=lambda r: r.eligibility.alias == LARGE),
            policy, context, evidence, experimental_synthetic=True)
        assert guarded.selected is not None and guarded.selected.alias == LARGE
    matched = [r for r in fixture_rows if all(r["labels"][r[k]]["usd"] is not None for k in ("baseline", "adaptive"))]
    baseline_usd = sum_known_amounts(r["labels"][r["baseline"]]["usd"] for r in matched)
    adaptive_usd = sum_known_amounts(r["labels"][r["adaptive"]]["usd"] for r in matched)
    assert baseline_usd is not None and adaptive_usd is not None and baseline_usd > 0
    costs = adaptive_usd - baseline_usd
    arms = {key: {"correct": sum(r["labels"][r[key]]["correct"] for r in fixture_rows), "delivered": len(fixture_rows),
                  "known_cost": sum(r["labels"][r[key]]["usd"] is not None for r in fixture_rows)}
            for key in ("baseline", "adaptive")}
    corpus = [{key: value for key, value in row.items() if key in ("case", "origin", "correct")} for row in evidence_cases]
    held_out_digest = fingerprint([{"id": row["id"], "task": row["task"],
        "labels": {alias: {k:v for k,v in label.items() if k != "available_at"} for alias,label in row["labels"].items()}}
        for row in fixture_rows])
    return {"frozen_policy": bundle, "policy_fingerprint": bundle.fingerprint, "cutoff": cutoff,
            "historical_cases_sha256": fingerprint(corpus), "held_out_cases_sha256": held_out_digest,
            "history": evidence_cases, "held_out": fixture_rows,
            "decisions": [{"baseline": a, "adaptive": b, "context": c, "adjustments": e} for a,b,c,_,e in frozen],
            "restrictions": {"cold_start": cold.selected, "mandatory_quality": protected.selected, "financial": guarded.selected,
                             "stream_excluded": [r.eligibility.alias for r in stream.candidates if r.status == "excluded"]},
            "metrics": {"workload": len(fixture_rows), "matched": len(matched), "arms": arms,
                        "baseline_usd": baseline_usd, "adaptive_usd": adaptive_usd, "difference_usd": costs,
                        "relative_change": costs / baseline_usd,
                        "correct_delivery_difference": Decimal(arms["adaptive"]["correct"]-arms["baseline"]["correct"])/len(fixture_rows),
                        "sdk_calls": 0, "timing": {k: _latencies(v) for k,v in samples.items()}}}


def simulated(seed_value: int, times: list[float | None] | None = None) -> tuple[dict, ...]:
    rng = Random(seed_value)
    actions = (*map(selection, ALIASES), selection("claude-haiku-4-5"))
    samples = []
    for index in range(240):
        group = index % 2
        allowed = actions if group else actions[:2]
        preferred = allowed[group]
        result = choose(preferred, allowed, 1000, draw=rng.randrange) if times is None else budgets.timed(
            times, choose, preferred, allowed, 1000, draw=rng.randrange,
        )
        assert result is not None
        assert sum(Fraction(x.numerator,x.denominator) for x in result.probabilities) == 1
        denied, unknown, delayed = index % 43 == 0, index % 17 == 0, index % 11 == 0
        samples.append({"id": f"assignment-{index}", "group": group, "choice": result,
                        "dispatch": not denied, "reward": None if denied or unknown else result.selected == preferred,
                        "available_step": None if denied or unknown else index + (10 if delayed else 1)})
    return tuple(samples)


async def contextual(root: Path) -> dict:
    from unittest.mock import patch
    from llm_cost_router.learning import runtime as adaptive_runtime

    samples: dict[str, list[float | None]] = defaultdict(list)
    fixture = simulated(40721, samples["assignment_calculation"])
    assert fixture == simulated(40721)
    async with isolated_gateway(_fixtures_for(set(FIXTURE)), 2, root) as (app, ledger):
        store, registry, operator = setup(app, ledger, guarded=True)
        control, _ = register(registry, operator, samples)
        candidate, _ = register(registry, operator, samples, choose_cost=True, parent=control)
        registry.transition(operator, control, expected_revision=0, reason="baseline")
        rng = Random(40721)
        experiment_id = uuid4()
        runtime = AdaptiveRuntime(registry, store, experiment_id=experiment_id, synthetic=True, draw=rng.randrange)
        definition = Experiment(id=experiment_id, name="b21-controlled", scope=SCOPE, control=control, candidate=candidate,
                                mode="controlled", tasks=(analyze_request(body()).task.primary,), aliases=ALIASES,
                                epsilon_bps=1000, maximum_assignments=3, maximum_hold_usd=Decimal(".1"))
        runtime.experiments.register(operator, definition)
        runtime.experiments.start(operator, experiment_id)
        app.state.adaptive_runtime = runtime
        from cryptography.fernet import Fernet
        from pydantic import SecretStr
        from llm_cost_router.api.idempotency import RequestIdempotency
        app.state.request_idempotency = RequestIdempotency(
            ledger, SecretStr(Fernet.generate_key().decode()), "isolated", "b21-fixture-scope", 60,
        )
        session_factory = adaptive_runtime.get_db_session
        @contextmanager
        def elapsed_session(sessions):
            started = perf_counter()
            try:
                with session_factory(sessions) as session:
                    yield session
            finally:
                samples["assignment_transaction"].append((perf_counter()-started)*1000)
        with patch.object(adaptive_runtime, "get_db_session", elapsed_session):
            first = await invoke(app, body(), tag="control-one", headers={"idempotency-key": "synthetic-1"})
        replay = await invoke(app, body(), tag="control-replay", headers={"idempotency-key": "synthetic-1"})
        assert first["sdk_calls"] == 1 and replay["sdk_calls"] == 0 and replay["replay"]
        before = window()
        initial = outcomes(runtime, experiment_id, before)[0]
        assert not initial["quality"] and initial["original"]
        now = await _next_clock_tick(before.as_of)
        assessment = _assessment(initial["request"], initial["original"], label(True, now), "passed")
        store.assessment(assessment)
        store.assessment(assessment)
        assert not outcomes(runtime, experiment_id, before)[0]["quality"]
        assert len(outcomes(runtime, experiment_id, window())[0]["quality"]) == 1
        from llm_cost_router.budget import routing as financial_routing
        original = financial_routing.persist_plan
        repo = ledger.budgets
        def stale(*args):
            original(*args)
            repo.revise(app.state.b21_period, capacity=Decimal(0), revision=1)
        with patch.object(financial_routing, "persist_plan", stale), patch.object(adaptive_runtime, "get_db_session", elapsed_session):
            denial = await invoke(app, body(), tag="control-denial")
        assert denial["sdk_calls"] == 0 and denial["status"] == 409 and denial["trace"]["assignment"]
        runtime.experiments.stop(operator, experiment_id)
        stopped = await invoke(app, body(), tag="control-stop")
        population = outcomes(runtime, experiment_id, window())
        assert len(population) == 2 and sum(x["original"] is not None for x in population) == 1
        assert all(x["propensity"] is not None for x in population)
        assert stopped["trace"]["experiment_state"] == "stopped_or_unavailable"
        actual = [first,replay,denial,stopped]
    frequencies = {str(group): dict(Counter(row["choice"].selected.alias for row in fixture if row["group"] == group))
                   for group in (0,1)}
    expected = {str(group): {row["choice"].eligible[index].alias: probability
                             for index, probability in enumerate(row["choice"].probabilities)}
                for group in (0,1) for row in fixture if row["group"] == group}
    return {"seed": 40721, "definition": definition, "simulation": fixture, "asgi": actual, "outcomes": population,
            "metrics": {"population": len(fixture), "frequencies": frequencies, "expected_probabilities": expected,
                        "cold_start_action": choose(selection(CHEAP), (), 1000),
                        "exploration": sum(r["choice"].explored for r in fixture),
                        "simulated_denial": sum(not r["dispatch"] for r in fixture), "sdk_calls": sum(r["sdk_calls"] for r in actual),
                        "late_assessments_visible": 1, "duplicate_assessments_suppressed": 1,
                        "unknown_reward": sum(r["reward"] is None for r in fixture),
                        "timing": {k: _latencies(v) for k,v in samples.items()}}}


async def shadow(root: Path) -> dict:
    samples: dict[str, list[float | None]] = defaultdict(list)
    async with isolated_gateway(_fixtures_for(set(FIXTURE)), 2, root) as (app, ledger):
        store, registry, operator = setup(app, ledger)
        control, _ = register(registry, operator, samples)
        candidate, bundle = register(registry, operator, samples, adaptive=True, parent=control)
        seed(app, ledger, registry.baseline)
        registry.transition(operator, control, expected_revision=0, reason="baseline")
        identity = uuid4()
        runtime = AdaptiveRuntime(registry, store, experiment_id=identity, synthetic=True)
        definition = Experiment(id=identity, name="b21-shadow", scope=SCOPE, control=control, candidate=candidate, mode="shadow")
        runtime.experiments.register(operator, definition)
        runtime.experiments.start(operator, identity)
        app.state.adaptive_runtime = runtime
        rows = [await invoke(app, body(i), tag=f"shadow-{i}") for i in range(2)]
        assert all(row["status"] == 200 and row["sdk_calls"] == 1 for row in rows)
        assert rows[0]["trace"]["selected"] != rows[0]["trace"]["shadow"]
        assert rows[1]["trace"]["selected"] == rows[1]["trace"]["shadow"]
        assert all(row["trace"]["assignment"] is None for row in rows)
    return {"definition": definition, "candidate": bundle, "cases": rows,
            "metrics": {"sdk_calls": sum(r["sdk_calls"] for r in rows), "shadow_counterfactual_observed": 0,
                        "timing": {"gateway": _latencies([r["ms"] for r in rows])}}}


async def lifecycle(root: Path) -> dict:
    samples: dict[str, list[float | None]] = defaultdict(list)
    async with isolated_gateway(_fixtures_for(set(FIXTURE)), 2, root) as (app, ledger):
        store, registry, operator = setup(app, ledger)
        v1, base = register(registry, operator, samples)
        v2, candidate = register(registry, operator, samples, adaptive=True, parent=v1)
        seed(app, ledger, registry.baseline)
        runtime = AdaptiveRuntime(registry, store, synthetic=True)
        app.state.adaptive_runtime = runtime
        rejected = []
        for name, action in (
            ("unauthorized", lambda: registry.transition(Operator(scope=Scope(deployment="other"), identity="other"),
                                                         v1, expected_revision=0, reason="baseline")),
            ("mismatched_evidence", lambda: registry.approve(operator, v2, *approval(registry, base), reason="review")),
            ("incompatible_constraints", lambda: registry.register(operator, base.model_copy(update={
                "routing": base.routing.model_copy(update={"min_quality": Decimal(0)}),
            }))),
        ):
            try:
                action()
            except RegistryConflict:
                rejected.append(name)
            else:
                raise AssertionError(name)
        budgets.timed(samples["activation"], registry.transition, operator, v1, expected_revision=0, reason="baseline")
        budgets.timed(samples["resolution"], registry.resolve)
        start = await invoke(app, body(), tag="lifecycle-v1")
        client = app.state.providers["openai"]._client
        generate = client.chat.completions.create
        entered, finish = asyncio.Event(), asyncio.Event()
        async def pause(**kwargs):
            if invocation.get().case.id == "lifecycle-inflight":
                entered.set()
                await finish.wait()
            return await generate(**kwargs)
        client.chat.completions.create = pause
        task = asyncio.create_task(invoke(app, body(), tag="lifecycle-inflight"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            budgets.timed(samples["activation"], registry.transition, operator, v2, expected_revision=1, reason="review")
        finally:
            # The transition is the synchronization point. Later request delivery
            # can take longer than the paused SDK fixture's independent timeout.
            finish.set()
        later = await invoke(app, body(), tag="lifecycle-v2")
        inflight = await task
        budgets.timed(samples["rollback"], registry.transition, operator, v1, expected_revision=2, reason="incident", action="rollback")
        restored = await invoke(app, body(), tag="lifecycle-rollback")
        rows = [start, inflight, later, restored]
        assert [r["model"] for r in rows] == [LARGE, LARGE, CHEAP, LARGE]
        assert [r["trace"]["pointer_revision"] for r in rows] == [1,1,2,3]
        assert all(r["sdk_calls"] == 1 for r in rows)
        audit = registry.history()
    return {"versions": {str(v1): base, str(v2): candidate}, "cases": rows, "activation_history": audit,
            "rejections": rejected, "metrics": {"registered": 2, "approved": 2, "activations": 2, "rollbacks": 1,
                                                "sdk_calls": sum(r["sdk_calls"] for r in rows),
                                                "timing": {k: _latencies(v) for k,v in samples.items()}}}


def arithmetic() -> dict:
    policy = AdaptivePolicy(id="arithmetic", scope=SCOPE.deployment, metric=METRIC)
    a = blend(Decimal(".78"), Decimal(".91"), policy, baseline_quality=Decimal(".78"), quality_share=Decimal(1))
    b = blend(Decimal(".85"), Decimal(".72"), policy, baseline_quality=Decimal(".85"), quality_share=Decimal(1))
    assert a[1] == Decimal(".832") and b[1] == Decimal(".798")
    return {"a": a, "b": b, "c_no_support": Decimal(".74")}
