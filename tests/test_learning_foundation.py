from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select
from unittest.mock import AsyncMock

from llm_cost_router import settings
from llm_cost_router.benchmarking.adaptive_foundation import offline_policy, timeline, window
from llm_cost_router.benchmarking.intelligent import benchmark_policy
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.database.learning_models import FeedbackRecord
from llm_cost_router.learning.diagnostics import comparisons, diagnose
from llm_cost_router.learning.feedback import Feedback, FeedbackDenied, LearningStore, Reviewer, Scope
from llm_cost_router.learning.history import QualityPoint, Window, cohort_metrics, read_history
from llm_cost_router.learning.offline import Manifest, ReplayCase, evaluate
from llm_cost_router.learning.stats import proportion, residuals
from llm_cost_router.providers.interface import ProviderResponseChunk
from llm_cost_router.router.policy import RoutingPolicy
from llm_cost_router.router.ranking import ObjectiveTrace
from test_gateway_ledger import FOREGROUND, foreground, setup
from test_ledger_migrations import migrate
from test_provider_fallback import BODY, install, sdk_error
from test_streaming_gateway import sse


def enroll(ledger, store, *, mode="unary", purpose="original", status="completed"):
    parent = ledger.create_request("fixture-request", "fixture-trace")
    store.enroll(parent, mode=mode, task="question_answering", complexity="low")
    attempt = ledger.prepare_attempt(parent, purpose=purpose, provider="openai", requested_model=FOREGROUND)
    ledger.mark_dispatched(attempt)
    ledger.finalize(attempt, AttemptEvidence(status=status, outcome="completed" if status == "completed" else None,
                                            received_response=status == "completed"))
    ledger.close_foreground(parent, None, expects_verification=False)
    return parent, attempt


def receipt(store, parent, attempt, *, delivery="json_sent", partial=False):
    store.receipt(parent, attempt, complete=True, delivery=delivery, partial=partial, decision=None, financial_denial=None)


def reviewer(store):
    return Reviewer(scope=store.scope, pseudonym="fixture-reviewer", source="user")


def test_feedback_immutable_chain_serialized_under_duplicate_submissions(ledger):
    clock = [datetime.now(UTC)]
    store = LearningStore(ledger.sessions, Scope(deployment="test"), clock=lambda: clock[0])
    parent, attempt = enroll(ledger, store)
    with pytest.raises(FeedbackDenied):
        store.submit(reviewer(store), Feedback(request=parent, answer=attempt, metric="satisfaction", value="positive"))
    receipt(store, parent, attempt)
    vote = Feedback(request=parent, answer=attempt, metric="satisfaction", value="positive")
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = tuple(pool.map(lambda _: store.submit(reviewer(store), vote), range(3)))
    assert len({row.id for row in result}) == 1
    before = clock[0]
    clock[0] += timedelta(seconds=1)
    with pytest.raises(FeedbackDenied):
        store.submit(reviewer(store), vote.model_copy(update={"value": "negative"}))
    second = store.submit(reviewer(store), vote.model_copy(update={"value": "negative", "supersedes": result[0].id}))
    assert second.revision == 2
    assert [x.id for x in store.feedback(parent, as_of=before)] == [result[0].id]
    assert [x.id for x in store.feedback(parent)] == [second.id]
    assert len(store.feedback(parent, effective=False)) == 2
    other = LearningStore(ledger.sessions, Scope(deployment="other"))
    with pytest.raises(FeedbackDenied):
        other.submit(reviewer(other), vote)
    with ledger.sessions() as session:
        assert len(session.scalars(select(FeedbackRecord)).all()) == 2


@pytest.mark.parametrize("delivery", ["failed", "disconnected", "sse_partial", "unknown"])
def test_feedback_requires_successful_delivery_and_replay_is_idempotent(ledger, delivery):
    store = LearningStore(ledger.sessions, Scope(deployment="test"))
    parent, attempt = enroll(ledger, store, mode="stream" if delivery.startswith("sse") else "unary")
    receipt(store, parent, attempt, delivery=delivery, partial=delivery == "sse_partial")
    vote = Feedback(request=parent, answer=attempt, metric="correctness", value="negative")
    with pytest.raises(FeedbackDenied):
        store.submit(reviewer(store), vote)
    if delivery == "failed":
        store.replay(parent, "json_sent")
        row = store.submit(reviewer(store), vote)
        store.replay(parent, "json_sent")
        assert store.submit(reviewer(store), vote) == row
        assert len(read_history(store, window(), origin="unverified")[0].attempts) == 1


def test_bounded_scope_and_provenance_are_applied_before_aggregation(ledger):
    live = LearningStore(ledger.sessions, Scope(deployment="a"), origin="live")
    synthetic = LearningStore(ledger.sessions, live.scope, origin="synthetic")
    other = LearningStore(ledger.sessions, Scope(deployment="b"), origin="live")
    request, attempt = enroll(ledger, live)
    receipt(live, request, attempt)
    enroll(ledger, synthetic)
    enroll(ledger, other)
    default = read_history(live, window())
    assert len(default) == 1 and default[0].delivered.id == attempt
    assert default[0].attempts[0].known_usd is None
    assert cohort_metrics(default)["missing_quality_answers"] == 1
    assert read_history(synthetic, window(), origin="synthetic")[0].features.request != request
    assert read_history(other, window())[0].features.request != request
    with pytest.raises(ValueError, match="window"):
        now = datetime.now(UTC)
        Window(now, now + timedelta(days=1), now, limit=501)
    assert diagnose(default[0]).disposition == "unavailable"


def test_populated_learning_downgrade_refuses_and_retains_evidence(ledger):
    store = LearningStore(ledger.sessions, Scope(deployment="migration"))
    parent, attempt = enroll(ledger, store)
    receipt(store, parent, attempt)
    vote = store.submit(reviewer(store), Feedback(request=parent, answer=attempt, metric="correctness", value="positive"))
    with ledger.sessions() as session:
        engine = session.get_bind()
    with pytest.raises(RuntimeError, match="cannot preserve"):
        migrate(engine, "009_budget_policies", downgrade=True)
    assert store.feedback(parent) == (vote,)
    assert ledger.snapshot(parent)[1][0].id == attempt


@pytest.mark.parametrize("stream", [False, True])
def test_opt_in_gateway_uses_actual_json_or_sse_delivery(monkeypatch, ledger, tmp_path, stream):
    monkeypatch.setattr(settings._settings, "learning_scope", "test-gateway")
    app = setup(monkeypatch, ledger, tmp_path)

    async def emit(_):
        yield ProviderResponseChunk(delta="safe synthetic answer", index=0)
        yield ProviderResponseChunk(provider="openai", model=FOREGROUND, reported_model=FOREGROUND,
                                    index=1, terminal=True, outcome="completed", usage=foreground().usage)
    with TestClient(app) as client:
        provider = app.state.providers["openai"]
        monkeypatch.setattr(provider, "stream", emit)
        mock = AsyncMock(return_value=foreground())
        monkeypatch.setattr(provider, "complete", mock)
        app.state.verification_mode = "off"
        response = client.post("/v1/completions", json={"prompt": "private fixture question", "stream": stream})
    assert response.status_code == 200
    payload = sse(response.text)[-1][1] if stream else response.json()
    parent = UUID(payload["financial"]["request_accounting"]["accounting_id"])
    store = app.state.learning
    recorded = read_history(store, window(), origin="unverified")[0]
    assert recorded.features.request == parent
    assert recorded.delivery == ("sse_terminal" if stream else "json_sent")
    assert recorded.complete and len(recorded.attempts) == 1
    assert "private fixture" not in repr(recorded)
    assert mock.await_count == (0 if stream else 1)
    accepted = store.submit(reviewer(store), Feedback(request=parent, answer=recorded.answer,
                                                       metric="task_completion", value="positive"))
    assert accepted.feedback.answer == recorded.delivered.id


def test_fallback_feedback_is_bound_to_delivery_not_original_attempt(monkeypatch, ledger, tmp_path):
    monkeypatch.setattr(settings._settings, "learning_scope", "test-fallback")
    app = setup(monkeypatch, ledger, tmp_path)
    original = AsyncMock(side_effect=[sdk_error(503), sdk_error(503)])
    with TestClient(app) as client:
        _, alternative = install(app, monkeypatch, original)
        app.state.verification_mode = "off"
        result = client.post("/v1/completions", json=BODY)
    assert result.status_code == 200 and original.await_count == 2 and alternative.await_count == 1
    store = app.state.learning
    row = read_history(store, window(), origin="unverified")[0]
    assert [item.purpose for item in row.attempts] == ["original", "retry", "fallback"]
    assert row.delivered.purpose == "fallback"
    with pytest.raises(FeedbackDenied):
        store.submit(reviewer(store), Feedback(request=row.features.request, answer=row.attempts[0].id,
                                               metric="correctness", value="positive"))
    store.submit(reviewer(store), Feedback(request=row.features.request, answer=row.delivered.id,
                                           metric="correctness", value="negative"))


def test_exact_residuals_and_uncertainty_keep_missing_coverage():
    values = residuals([(Decimal(a), Decimal(b) if b else None)
                        for a, b in ((".004", ".005"), (".006", ".004"), (".010", ".014"), (".012", None))])
    assert values.signed == (Decimal(".001"), Decimal("-.002"), Decimal(".004"))
    assert values.absolute_sum == Decimal(".007") and values.bias == Decimal(".001") and values.missing == 1
    assert proportion(0, 0).observed is None
    assert proportion(10, 10).observed == 1 and not proportion(10, 10).sufficient
    assert proportion(90, 100).wilson95[0] > proportion(10, 10).wilson95[0]


@pytest.mark.asyncio
async def test_temporal_cutoffs_and_late_financial_reconciliation():
    evidence = await timeline(settings.PROJECT_ROOT)
    rows = evidence["stages"]
    assert [row["attempts"] for row in rows] == [0, 1, 1, 1, 1]
    assert [row["assessments"] for row in rows] == [0, 0, 1, 1, 1]
    assert [row["feedback"] for row in rows] == [0, 0, 0, 1, 1]
    assert rows[-2]["known_usd"] is None and rows[-1]["known_usd"] > 0


@pytest.mark.asyncio
async def test_frozen_ranking_keeps_unobserved_actions_unsupported():
    report = await offline_policy(settings.PROJECT_ROOT)
    metrics = report["logged"]["metrics"]["cost-oriented"]
    assert metrics["workload"] == 30
    assert metrics["supported"] == 18 and metrics["unsupported"] == 12
    assert report["off_policy"]["status"] == "unsupported"
    assert report["fixture"]["policy_count"] == 3
    assert report["metrics"]["repeat_identical"]
    corpus = tuple(ReplayCase.model_validate(item) for item in report["inputs"]["fixture"])
    manifest = Manifest.model_validate(report["fixture"]["manifest"])
    policy = RoutingPolicy.model_validate(report["inputs"]["policies"][0])
    with pytest.raises(ValueError, match="checksum"):
        evaluate(manifest, corpus[::-1], policy, ())
    with pytest.raises(ValueError, match="mandatory"):
        changed = benchmark_policy("changed").model_copy(update={"allow_unverified_availability": False})
        evaluate(manifest, corpus, policy, (changed,))
    with pytest.raises(ValueError, match="future features"):
        ReplayCase.model_validate({**corpus[0].model_dump(), "features_at": manifest.outcome_cutoff})
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate(manifest, (corpus[0], corpus[0]), policy, ())
    pending = evaluate(manifest.model_copy(update={"outcome_cutoff": manifest.feature_end}), corpus, policy, ())
    assert pending["metrics"][policy.id]["supported"] == 0


def test_diagnostic_rejects_mismatched_cost_context_and_quality_scale():
    from llm_cost_router.cost.pricing import PricingContext
    from llm_cost_router.learning.history import Attempt
    from llm_cost_router.router.prediction_evidence import QualityMethod

    at = datetime.now(UTC)
    context = PricingContext()
    original = Attempt(UUID(int=1), UUID(int=2), "original", "openai", "same-model", at, at, "completed",
                       "same-model", "completed", 12, Decimal(".005"), Decimal(".005"), at, at, "stored-price",
                       None, None, None, price_context=context)
    identity = SimpleNamespace(provider="openai", native_model="same-model", revision=None)
    cost = ObjectiveTrace(objective="cost", unit="USD", value=Decimal(".004"), lower=Decimal(0), upper=Decimal(1),
                          weight=Decimal(1), price_id="stored-price", cost_scope="foreground_generation_supported_token_charges",
                          output_basis="expected", price_conditions=context)
    method = QualityMethod(method="deterministic:pass/v1", evaluator="local/v1", reference="rubric/v1:dataset/v1",
                           scale_min=0, scale_max=1, selection="selective")
    quality = ObjectiveTrace(objective="quality", unit="method_score", value=Decimal(".7"), lower=Decimal(0),
                             upper=Decimal(1), weight=Decimal(1), quality_method=method)
    fixture = QualityPoint(original.id, "deterministic", "pass/v1", "local/v1", "rubric/v1", "dataset/v1",
                           "selective", "synthetic_fixture", (0, 1), Decimal(0), False, at)
    compared = comparisons(SimpleNamespace(eligibility=SimpleNamespace(identity=identity), objectives=(cost, quality)),
                           original, adapter_latency=True, points=(fixture,))
    assert [(row.actual, row.matching, row.corrected) for row in compared] == [
        (Decimal(".005"), "matched", True), (Decimal(0), "matched", False),
    ]
    scenario = cost.model_copy(update={"output_basis": "request_limit"})
    mismatched = quality.model_copy(update={"quality_method": method.model_copy(update={"scale_max": 5})})
    compared = comparisons(SimpleNamespace(eligibility=SimpleNamespace(identity=identity), objectives=(scenario, mismatched)),
                           original, adapter_latency=True, points=(fixture,))
    assert [row.matching for row in compared] == ["price_scope_or_scenario_incompatible", "quality_method_incompatible"]
