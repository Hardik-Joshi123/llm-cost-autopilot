"""Bounded B20 workloads exercising the actual gateway, ledger and frozen B11 ranker."""

import asyncio
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.benchmarking import budget_management, budgets
from llm_cost_router.benchmarking.intelligent import FIXTURE, benchmark_policy, synthetic_history
from llm_cost_router.benchmarking.metrics import _latencies
from llm_cost_router.benchmarking.runner import _fixtures_for, isolated_gateway
from llm_cost_router.classifier.request_features import extract_features
from llm_cost_router.core.request_context import RequestContext
from llm_cost_router.cost.ledger_evidence import AttemptEvidence, PricingSnapshot
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.cost.calculation import calculate_actual_cost
from llm_cost_router.cost.reconciliation import apply_correction, evidence_input
from llm_cost_router.database.learning_models import LearningRequest
from llm_cost_router.database.quality_audit import append_quality
from llm_cost_router.evaluation.contracts import ObservedModel, Versioned
from llm_cost_router.evaluation.thresholds import QualityDecision
from llm_cost_router.learning.diagnostics import diagnose, summarize
from llm_cost_router.learning.feedback import Feedback, FeedbackDenied, LearningStore, Reviewer, Scope
from llm_cost_router.learning.history import Window, cohort_metrics, features, quality_points, read_history
from llm_cost_router.learning.offline import Manifest, Outcome, ReplayCase, evaluate, fixture_digest, replay_case
from llm_cost_router.learning.stats import proportion, residuals
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.router.decision import make_decision
from llm_cost_router.router.eligibility import ModelIdentity
from llm_cost_router.router.policy import Bounds, Weights
from llm_cost_router.router.prediction_evidence import EvidenceBook
from llm_cost_router.router.profiles import adapter_declarations, profile_candidates
from llm_cost_router.router.ranking import Selection, rank_candidates
from llm_cost_router.verification.escalation import AnswerIdentity, ConsideredCandidate, EscalationDecision
from llm_cost_router.verification.selective import VerificationDecision

COSTS = (("0.004", "0.005"), ("0.006", "0.004"), ("0.010", "0.014"), ("0.012", None))
MODES = ("feedback", "history", "diagnostics", "offline-policy")


def window(at=None):
    now = datetime.now(UTC)
    return Window(now - timedelta(days=1), now + timedelta(days=1), at or now)


def timing(samples):
    return {name: _latencies(values) for name, values in samples.items()}


async def _next_clock_tick(previous: datetime) -> datetime:
    # Windows wall-clock reads can repeat across consecutive commits. The
    # timeline experiment needs cutoffs strictly before each next observation.
    async with asyncio.timeout(1):
        while (observed := datetime.now(UTC)) <= previous:
            await asyncio.sleep(.001)
    return observed


async def feedback(root: Path) -> dict:
    samples: dict[str, list[float | None]] = defaultdict(list)
    recorded = []
    totals: Counter[str] = Counter()
    effective = []

    def observe(store, arm, name, parent, calls):
        if arm != "off" or name not in ("original", "retry", "fallback", "escalation", "replay-after-lost-send"):
            return
        cohort = read_history(store, window(), origin="synthetic")
        history = next(row for row in cohort if row.features.request == parent)
        answer = history.delivered
        assert answer is not None, name
        assert answer.purpose == {"escalation": "escalation", "retry": "retry", "fallback": "fallback"}.get(name, "original")
        if name == "replay-after-lost-send":
            assert history.replayed_at is not None
        user = Reviewer(scope=store.scope, pseudonym="fixture-user", source="user")
        operator = Reviewer(scope=store.scope, pseudonym="fixture-operator", source="operator")
        other = Reviewer(scope=Scope(deployment="other-scope"), pseudonym="fixture-user", source="user")
        before = tuple(quality_points(row) for row in history.assessments)
        vote = budgets.timed(samples["validation"], Feedback, request=parent, answer=answer.id,
                             metric="satisfaction", value="positive")

        def submit(reviewer, item):
            totals["submissions"] += 1
            return budgets.timed(samples["persistence"], store.submit, reviewer, item)

        initial = submit(user, vote)
        duplicate = submit(user, vote)
        assert duplicate == initial
        totals["duplicates"] += 1
        negative = submit(user, Feedback(request=parent, answer=answer.id, metric="correctness", value="negative"))
        conflicting = submit(operator, Feedback(request=parent, answer=answer.id, metric="correctness", value="positive"))
        correction = submit(user, Feedback(request=parent, answer=answer.id, metric="satisfaction", value="negative",
                                           reason="unhelpful", supersedes=initial.id))
        try:
            submit(other, vote)
        except FeedbackDenied:
            totals["rejected"] += 1
        else:
            raise AssertionError("Cross-scope feedback accepted")
        after = next(row for row in read_history(store, window(), origin="synthetic") if row.features.request == parent)
        assert tuple(quality_points(row) for row in after.assessments) == before
        assert len(after.attempts) == len(history.attempts) == calls
        entries = budgets.timed(samples["deduplication"], store.feedback, parent)
        assert len(entries) == 3 and len(store.feedback(parent, effective=False)) == 4
        effective.extend(entries)
        totals["accepted_persisted"] += 4
        totals["corrections"] += 1
        recorded.append({"case": name, "attempt": answer.id, "purpose": answer.purpose, "request": parent,
                         "authoritative_quality_points": sum(map(len, before)),
                         "persisted": [x.model_dump(mode="json") for x in (initial, negative, conflicting, correction)],
                         "effective": [item.id for item in entries], "sdk_invocations_before_and_after": calls})

    await budgets.gateway(root, learning_observer=observe)
    assert len(recorded) == 5
    return {"source": "B18 actual ASGI offline workload", "cases": recorded,
            "metrics": {**totals, "effective": len(effective), "additional_provider_calls": 0,
                        "ratings": dict(Counter(f"{x.reviewer.source}:{x.feedback.metric}:{x.feedback.value}" for x in effective)),
                        "local_ms": timing(samples)}}


async def timeline(root: Path) -> dict:
    price = _fixtures_for({budgets.MODEL})
    async with isolated_gateway(price, 1, root) as (app, fixture_ledger):
        ledger = ProviderCallLedger(fixture_ledger.sessions)
        store = LearningStore(ledger.sessions, Scope(deployment="b20-timeline"), origin="synthetic")
        correlation = RequestContext(request_id=uuid4().hex, trace_id=uuid4().hex)
        parent = ledger.create_request(correlation.request_id, correlation.trace_id)
        store.enroll(parent, mode="unary", task="question_answering", complexity="low")
        legacy = Selection(alias=budgets.MODEL, identity=ModelIdentity.from_model(MODEL_REGISTRY[budgets.MODEL]))
        decision = make_decision("shadow", correlation, legacy, None, feature_schema=None, profile_version=None)
        attempt = ledger.prepare_attempt(parent, purpose="original", provider="openai", requested_model=budgets.MODEL, decision=decision)
        first = datetime.now(UTC)
        dispatched = await _next_clock_tick(first)
        ledger.mark_dispatched(attempt, dispatched)
        actual = calculate_actual_cost("openai", budgets.MODEL, budgets.MODEL, None, registry=app.state.pricing_registry,
                                       context=price.context_for("openai", budgets.MODEL), started_at=dispatched)
        ledger.finalize(attempt, AttemptEvidence.capture("completed", actual, None, received_response=True,
                                                         outcome="completed", provider_response_id="timeline-charge"))
        ledger.close_foreground(parent, None, expects_verification=False)
        store.receipt(parent, attempt, complete=True, delivery="json_sent", partial=False,
                      decision=decision.bind(parent, attempt), financial_denial=None)
        second = datetime.now(UTC)
        await _next_clock_tick(second)
        # Run a separately published controlled assessment. An indeterminate
        # threshold result deliberately contributes no observed-correctness claim.
        from llm_cost_router.benchmarking.recovery import _cases
        from llm_cost_router.evaluation.contracts import EvaluationInput
        from llm_cost_router.evaluation.registry import LOCAL_EVALUATOR

        fixture = _cases(root)[0]
        local = LOCAL_EVALUATOR.evaluate(EvaluationInput(id="timeline-local", case=fixture.case, answer=fixture.alternative,
                                                         outcome="completed", mode="unary", provenance="synthetic_fixture"))
        assessment = _assessment(parent, attempt, local, "indeterminate")
        store.assessment(assessment)
        third = datetime.now(UTC)
        await _next_clock_tick(third)
        vote = store.submit(Reviewer(scope=store.scope, pseudonym="synthetic-reviewer", source="user"),
                            Feedback(request=parent, answer=attempt, metric="correctness", value="negative"))
        fourth = datetime.now(UTC)
        await _next_clock_tick(fourth)
        correction = evidence_input.validate_python({
            "kind": "external_usage", "source": "synthetic-export", "evidence_id": "timeline-usage", "observed_at": fourth,
            "accounting_id": parent, "provider": "openai", "receipt": "timeline-charge", "native_model": budgets.MODEL,
            "dispatched_at": dispatched, "input_tokens": 150, "output_tokens": 20, "cached_read": 0, "cache_creation": 0,
        })
        correction_id = apply_correction(ledger, correction, approved_by="synthetic-operator")
        fifth = datetime.now(UTC)
        assert first < second < third < fourth < fifth
        views = [read_history(store, window(at), origin="synthetic")[0] for at in (first, second, third, fourth, fifth)]
        assert views[0].decision is not None and views[0].decision.id == decision.id
        assert not views[0].attempts and views[1].attempts[0].known_usd is None
        assert len(views[2].assessments) == 1 and not views[2].feedback and views[2].attempts[0].corrected_at is None
        assert views[3].feedback[0].id == vote.id and views[3].attempts[0].corrected_at is None
        assert views[4].attempts[0].corrected_at is not None
        with ledger.sessions() as session:
            entry = session.get(LearningRequest, parent)
            assert entry and features(entry, first) == views[0].features
        unknown = LearningStore(ledger.sessions, store.scope)
        unknown_request = ledger.create_request("synthetic-unverified", "synthetic-unverified")
        unknown.enroll(unknown_request, mode="unary", task="question_answering", complexity="low")
        second_scope = LearningStore(ledger.sessions, Scope(deployment="separate-deployment"), origin="synthetic")
        partial_request = ledger.create_request("synthetic-partial", "synthetic-partial")
        second_scope.enroll(partial_request, mode="unary", task="code_generation", complexity="medium")
        partial = ledger.prepare_attempt(partial_request, purpose="original", provider="openai", requested_model=budgets.MODEL)
        ledger.mark_dispatched(partial)
        ledger.finalize(partial, AttemptEvidence(status="completed", currency="USD", subtotal=Decimal(".003"), charge_status="partial"))
        ambiguous_request = ledger.create_request("synthetic-pending", "synthetic-pending")
        second_scope.enroll(ambiguous_request, mode="stream", task="summarization", complexity="medium")
        pending = ledger.prepare_attempt(ambiguous_request, purpose="original", provider="openai", requested_model=budgets.MODEL)
        ledger.mark_dispatched(pending)
        segmented = read_history(second_scope, window(), origin="synthetic")
        scoped = read_history(unknown, window(), origin="unverified")
        assert len(scoped) == 1 and scoped[0].features.request == unknown_request and not read_history(unknown, window())
        assert len(segmented) == 2 and all(len(row.attempts) == 1 for row in segmented)
        return {"request": parent, "decision": decision.id, "attempt": attempt, "correction": correction_id,
                "additional_scope": cohort_metrics(segmented), "explicit_unverified_ids": [row.features.request for row in scoped],
                "stages": [{"cutoff": at, "attempts": len(row.attempts), "assessments": len(row.assessments),
                            "feedback": len(row.feedback), "known_usd": row.attempts[0].known_usd if row.attempts else None}
                           for at, row in zip((first, second, third, fourth, fifth), views, strict=True)]}


def _assessment(parent, attempt, local, quality) -> VerificationDecision:
    return VerificationDecision(
        id=uuid4(), mode="selective", at=datetime.now(UTC), policy=None, fingerprint=None, population="fixture",
        request_id="0" * 32, trace_id="0" * 32, accounting_id=parent, foreground_attempt=attempt, evaluated_model=None,
        analysis_version=None, task="question_answering", complexity="low", outcome="completed", required=True,
        strategy="local", status="local", reason="fixture_label", quality=QualityDecision(status=quality, reason="fixture"),
        local=local, origin="synthetic_fixture",
    )


async def diagnostic_control(root: Path) -> dict:
    from llm_cost_router.benchmarking.recovery import _cases
    from llm_cost_router.evaluation.contracts import EvaluationInput
    from llm_cost_router.evaluation.registry import LOCAL_EVALUATOR

    model = "gpt-4o-mini"
    other = "gpt-4o"
    pricing = _fixtures_for(set(FIXTURE))
    registry = pricing.build_registry(PricingRegistry(records=()))
    now = datetime.now(UTC)
    history = EvidenceBook(synthetic_history(pricing, now))
    policy = benchmark_policy("cost-first").model_copy(update={
        "allow": (model, other), "cost": Bounds(lower=Decimal(0), upper=Decimal(".040")),
    })
    legacy = Selection(alias=model, identity=ModelIdentity.from_model(MODEL_REGISTRY[model]))
    sample = _cases(root)[0]
    async with isolated_gateway(pricing, 1, root) as (app, fixture):
        ledger = ProviderCallLedger(fixture.sessions)
        store = LearningStore(ledger.sessions, Scope(deployment="b20-diagnostic-control"), origin="synthetic")
        request = CompletionRequest(prompt="Count the items in the fixed synthetic case.")
        profiles = profile_candidates(request, extract_features(request), MODEL_REGISTRY, adapter_declarations(app.state.providers),
                                      pricing=pricing, prices=registry, history=history, at=now,
                                      credentials=dict.fromkeys(app.state.providers, True), quality_method=policy.quality_method)
        native_price = next(record for record in registry.records if record.native_model == model)
        observed_context = pricing.context_for("openai", model)
        for index, (quoted, settled) in enumerate(COSTS):
            controlled = profiles.model_copy(update={"candidates": tuple(
                row.model_copy(update={"cost": row.cost.model_copy(update={"foreground_estimate": Decimal(quoted)})})
                if row.eligibility.alias == model and row.cost else row.model_copy(update={
                    "cost": row.cost.model_copy(update={"foreground_estimate": Decimal(".020")}),
                }) if row.eligibility.alias == other and row.cost else row for row in profiles.candidates
            )})
            ranking = rank_candidates(controlled, policy, mode="unary", legacy=legacy, experimental_synthetic=True)
            assert ranking.selected == legacy
            correlation = RequestContext(request_id=uuid4().hex, trace_id=uuid4().hex)
            parent = ledger.create_request(correlation.request_id, correlation.trace_id)
            store.enroll(parent, mode="unary", task="question_answering", complexity="low")
            decision = make_decision("intelligent", correlation, legacy, ranking,
                                     feature_schema=profiles.feature_schema, profile_version=profiles.version)
            original = ledger.prepare_attempt(parent, purpose="original", provider="openai", requested_model=model, decision=decision)
            ledger.mark_dispatched(original)
            ledger.finalize(original, AttemptEvidence(
                status="completed", outcome="completed", received_response=True, reported_model=model, latency_ms=900,
                currency="USD", price=PricingSnapshot.capture(native_price), context=observed_context,
                total=Decimal(settled) if settled else None, charge_status="calculated" if settled else "missing_usage",
            ))
            ledger.close_foreground(parent, None, expects_verification=index == 0)
            if index == 0:
                ledger.transition_verification(parent, "running")
                original_label = LOCAL_EVALUATOR.evaluate(EvaluationInput(
                    id="paired-original", case=sample.case, answer=sample.original, outcome="completed",
                    mode="unary", provenance="synthetic_fixture",
                ))
                original_evaluation = _assessment(parent, original, original_label, "failed")
                append_quality(ledger.sessions, parent, original, "original_evaluation", original_evaluation)
                anchor = AnswerIdentity(attempt_id=original, alias=model, requested=ObservedModel(provider="openai", native_model=model),
                                        outcome="completed")
                target = ConsideredCandidate(alias=other, identity=ObservedModel(provider="openai", native_model=other), reasons=())
                authorization = EscalationDecision(
                    id=uuid4(), policy=Versioned(id="b20-controlled-escalation"), fingerprint=policy.fingerprint,
                    accounting_id=parent, request_id=correlation.request_id, trace_id=correlation.trace_id, original=anchor,
                    quality=original_evaluation.quality, delivery="undelivered", state="planned", reason="fixture",
                    target=target, candidates=(target,), allowed_operations=1, planned_operations=1,
                )
                append_quality(ledger.sessions, parent, original, "authorization", authorization)
                alternative = ledger.prepare_attempt(parent, purpose="escalation", provider="openai", requested_model=other,
                                                     predecessor=original)
                ledger.mark_dispatched(alternative)
                ledger.finalize(alternative, AttemptEvidence(status="completed", outcome="completed", reported_model=other,
                                                             received_response=True))
                local = LOCAL_EVALUATOR.evaluate(EvaluationInput(id="paired-alternative", case=sample.case, answer=sample.alternative,
                                                                 outcome="completed", mode="unary", provenance="synthetic_fixture"))
                append_quality(ledger.sessions, parent, alternative, "alternative_evaluation",
                               _assessment(parent, alternative, local, "passed"))
                ledger.transition_verification(parent, "completed")
            store.receipt(parent, original, complete=True, delivery="json_sent", partial=False,
                          decision=decision.bind(parent, original), financial_denial=None)
        records = tuple(map(diagnose, read_history(store, window(), origin="synthetic")))
    summary = summarize(records)
    costs = summary["residuals"]["cost"]
    assert costs.signed == (Decimal(".001"), Decimal("-.002"), Decimal(".004"))
    assert costs.missing == 1 and summary["known_alternatives"] == 1
    assert summary["findings"]["latency_underestimate"] == 4
    return {"cases": [asdict(row) for row in records], "metrics": summary}


async def history(root: Path) -> dict:
    samples: dict[str, list[float | None]] = defaultdict(list)
    final = {}
    cases = []

    def observe(store, arm, name, parent, calls):
        scope = window()
        records = budgets.timed(samples["query"], read_history, store, scope, origin="synthetic")
        row = next(item for item in records if item.features.request == parent)
        assert len(row.attempts) == calls
        assert read_history(store, scope) == ()
        if name == "durable-worker":
            assert len(row.assessments) == 1 and row.assessments[0].source == "worker"
        final[arm] = budgets.timed(samples["aggregation"], cohort_metrics, records)
        cases.append({"arm": arm, "case": name, "request": parent, "delivery": row.delivery, "answer": row.answer,
                      "replayed_at": row.replayed_at, "attempts": [asdict(a) for a in row.attempts],
                      "quality_evidence": [a.decision.id for a in row.assessments]})

    workload = await budgets.gateway(root, learning_observer=observe)
    assert len(cases) == 28
    return {"source": "B18 actual ASGI and worker harness", "cases": cases,
            "metrics": {"arms": final, "local_ms": timing(samples),
                        "proportions": {str(n): asdict(proportion(k, n)) for n, k in ((100, 90), (10, 10), (50, 40))}},
            "source_manifest_sha256": workload["manifest_sha256"], "timeline": await timeline(root)}


async def diagnostics(root: Path) -> dict:
    samples: dict[str, list[float | None]] = defaultdict(list)
    diagnostics_by_scope = {}
    fixture = residuals([(Decimal(predicted), Decimal(actual) if actual else None) for predicted, actual in COSTS])
    assert fixture.signed == (Decimal(".001"), Decimal("-.002"), Decimal(".004"))
    assert fixture.absolute_sum == Decimal(".007") and fixture.bias == Decimal(".001") and fixture.missing == 1

    def observe(store, arm, case):
        records = budgets.timed(samples["reconstruction"], read_history, store, window(), origin="synthetic")
        rows = budgets.timed(samples["calculation"], lambda: tuple(map(diagnose, records)))
        diagnostics_by_scope[arm] = rows
        if arm == "budget-aware" and case == "stale-snapshot":
            assert any(f.code == "stale_budget_snapshot" for row in rows for f in row.findings)

    workload = await budget_management.routing_experiment(root, learning_observer=observe)
    control = await diagnostic_control(root)
    return {"source": "B19 actual ASGI workload and exact Decimal fixture",
            "source_manifest_sha256": workload["manifest_sha256"],
            "cases": {arm: [asdict(row) for row in rows] for arm, rows in diagnostics_by_scope.items()},
            "controlled_ledger": control,
            "metrics": {"arms": {arm: summarize(rows) for arm, rows in diagnostics_by_scope.items()},
                        "arithmetic": asdict(fixture), "local_ms": timing(samples)}}


async def offline_policy(root: Path) -> dict:
    samples: dict[str, list[float | None]] = defaultdict(list)
    when = datetime(2026, 11, 15, tzinfo=UTC)
    aliases = ("gpt-4o-mini", "gpt-4o", "claude-haiku-4-5")
    pricing = _fixtures_for(set(FIXTURE))
    registry = pricing.build_registry(PricingRegistry(records=()))
    book = EvidenceBook(synthetic_history(pricing, when))
    baseline = benchmark_policy("quality-first").model_copy(update={"allow": aliases})
    cost = baseline.model_copy(update={"id": "cost-oriented", "weights": Weights(cost=Decimal(100), latency=Decimal(1), quality=Decimal(1))})
    quality = baseline.model_copy(update={"id": "quality-oriented", "weights": Weights(cost=Decimal(1), latency=Decimal(1), quality=Decimal(250))})
    identity = {alias: ModelIdentity.from_model(MODEL_REGISTRY[alias]) for alias in aliases}
    legacy = Selection(alias=aliases[0], identity=identity[aliases[0]])
    cases = []
    async with isolated_gateway(pricing, 1, root) as (app, _):
        for group, text in enumerate(("List the main colors.", "Summarize a short scientific passage.", "Explain how to test a hypothesis.")):
            request = CompletionRequest(prompt=text)
            profiles = profile_candidates(request, extract_features(request), MODEL_REGISTRY, adapter_declarations(app.state.providers),
                                          pricing=pricing, prices=registry, history=book, at=when,
                                          credentials=dict.fromkeys(app.state.providers, True), quality_method=baseline.quality_method)
            for index in range(10):
                labels = tuple(Outcome(
                    identity=identity[alias], available_at=when + timedelta(hours=1), status="delivered" if (index + n) % 13 else "withheld",
                    correct=(index * 3 + group * 2 + n) % 10 != 0 if (index + n) % 13 else None,
                    operational_success=(index + n) % 13 != 0, known_usd=Decimal(3 + n * 2 + group).scaleb(-4) if index != 7 else None,
                    complete_usd=Decimal(3 + n * 2 + group).scaleb(-4) if index not in (4, 7) else None,
                    adapter_ms=float(500 + 70 * n + 2 * index + group), provenance="synthetic", quality_method="independent-fixture-v1",
                ) for n, alias in enumerate(aliases))
                cases.append(ReplayCase(id=f"fixture-{group}-{index}", family=f"family-{group}-{index}", task=f"fixture-task-{group}",
                                        decision_at=when, features_at=when - timedelta(minutes=1), mode="unary", profiles=profiles,
                                        legacy=legacy, labels=labels, finance_required=True, finance_at=when - timedelta(minutes=1),
                                        allowed_financial=tuple(identity.values())))
    frozen = tuple(cases)
    manifest = Manifest(name="b20-fixture", source="independent-b20-case-outcomes", provenance="synthetic",
                        mode="fully_labeled_fixture", feature_start=when - timedelta(days=1), feature_end=when + timedelta(minutes=1),
                        outcome_cutoff=when + timedelta(days=1), baseline=baseline.fingerprint, cases_sha256=fixture_digest(frozen),
                        label_rule="fixed-index-arithmetic-v1")
    choice = rank_candidates(frozen[0].profiles, cost, mode="unary", legacy=legacy, experimental_synthetic=True).selected
    other = rank_candidates(frozen[0].profiles, baseline, mode="unary", legacy=legacy, experimental_synthetic=True).selected
    assert choice and other and choice.identity != other.identity
    logged = tuple(case.model_copy(update={
        "observed": choice.identity if index < 18 else other.identity,
        "labels": tuple(label for label in case.labels if label.identity == (choice.identity if index < 18 else other.identity)),
    }) for index, case in enumerate(frozen))
    logged_manifest = manifest.model_copy(update={
        "name": "b20-logged-replay", "mode": "observed_selected_action", "cases_sha256": fixture_digest(logged),
    })
    for case in frozen:
        budgets.timed(samples["ranking_replay"], replay_case, case, baseline, manifest)
    full = budgets.timed(samples["evaluation"], evaluate, manifest, frozen, baseline, (cost, quality))
    repeated = evaluate(manifest, frozen, baseline, (cost, quality))
    assert full == repeated
    replay = budgets.timed(samples["evaluation"], evaluate, logged_manifest, logged, baseline, (cost,))
    selected = replay["metrics"]["cost-oriented"]
    assert selected["supported"] == 18 and selected["unsupported"] == 12
    unsupported = evaluate(logged_manifest.model_copy(update={"mode": "logged_off_policy"}), logged, baseline, (cost,))
    assert unsupported["status"] == "unsupported"
    return {"source": "B11 frozen policies and independent synthetic labels", "fixture": full, "logged": replay,
            "off_policy": unsupported,
            "inputs": {"fixture": [case.model_dump(mode="json", exclude={"profiles": {"timing"}}) for case in frozen],
                       "logged_sha256": logged_manifest.cases_sha256,
                       "policies": [policy.model_dump(mode="json") for policy in (baseline, cost, quality)]},
            "metrics": {"repeat_identical": True, "fixture": full["metrics"], "logged": replay["metrics"], "local_ms": timing(samples)}}
