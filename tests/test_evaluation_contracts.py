from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import pytest
from pydantic import ValidationError

from llm_cost_router.evaluation.contracts import EvaluationCase, EvaluationInput, MetricResult, Normalization, Versioned
from llm_cost_router.evaluation.engine import LocalEvaluator, Metric
from llm_cost_router.providers.interface import ProviderResponse, ProviderResponseChunk


def case(*, names=("check",), reference=None):
    return EvaluationCase.model_validate({
        "id": "case-k", "family": "family-k", "dataset": {"id": "fixture-dataset", "version": "4"},
        "request": {"messages": [{"role": "user", "content": "PRIVATE PROMPT"}]}, "category": "unknown",
        "category_source": "unknown", "language": "en", "split": "development", "difficulty": "basic",
        "provenance": "codex-synthetic-author-v1", "annotation": "closed reference",
        "rubric": {"id": "rubric-k", "version": "2", "metrics": [{"id": name} for name in names]},
        "reference": reference,
    })


def local_input(record, *, outcome="completed", **fields):
    return EvaluationInput(id="attempt-fixture", case=record, answer="PRIVATE ANSWER", outcome=outcome,
                           provenance="synthetic_fixture", mode="unary", **fields)


def zero(request, spec, identity):
    return MetricResult(metric=identity, normalization=spec.normalization, status="evaluated",
                        score=0, raw_value=0, unit="binary", direction="higher", passed=False)


def fail(*args):
    raise RuntimeError("SENSITIVE_PROVIDER_PAYLOAD")


def evaluator():
    entries = {
        "check": Metric(Versioned(id="check", version="3"), None, zero, "dry-run"),
        "ref-check": Metric(Versioned(id="ref-check"), frozenset({"text"}), zero, "dry-run"),
        "broken": Metric(Versioned(id="broken"), None, fail, "dry-run"),
    }
    return LocalEvaluator(entries)


def test_explicit_partial_metrics_serialize_without_content():
    record = case(names=("check", "ref-check", "broken", "unknown"))
    entered = local_input(record)
    engine = evaluator()
    summary = engine.evaluate(entered)
    assert summary.status == "partial" and summary.reference == "missing"
    assert (summary.requested, summary.evaluated, summary.overall_score) == (4, 1, None)
    assert [item.status for item in summary.metrics] == ["evaluated", "unavailable", "evaluation_error", "unsupported"]
    assert summary.metrics[0].score == Decimal(0) and summary.metrics[1].score is None
    assert (summary.rubric.version, summary.dataset.version, summary.metrics[0].metric.version) == ("2", "4", "3")
    assert "PRIVATE" not in entered.model_dump_json() + summary.model_dump_json()
    assert "SENSITIVE" not in summary.model_dump_json()
    assert summary.model_dump_json() == engine.evaluate(entered).model_dump_json()


@pytest.mark.parametrize("score", ["NaN", "Infinity", "-0.1", "1.1"])
def test_invalid_metric_values_rejected(score):
    with pytest.raises(ValidationError):
        MetricResult(metric=Versioned(id="check"), normalization=Normalization(), status="evaluated",
                     score=score, raw_value=score, unit="ratio", direction="higher")


@pytest.mark.parametrize(("outcome", "status"), [
    ("truncated", "incomplete"), ("incomplete", "incomplete"), ("blocked", "not_applicable"), ("unknown", "incomplete"),
])
def test_incomplete_and_blocked_outcomes(outcome, status):
    summary = evaluator().evaluate(local_input(case(), outcome=outcome))
    assert summary.status == "unavailable" and summary.outcome == outcome
    assert summary.metrics[0].status == status and summary.metrics[0].score is None


def test_normalized_response_uses_real_identity_only_and_links_attempt():
    response = ProviderResponse(provider="openai", model="display-alias", content="PRIVATE ANSWER",
                                request_id=uuid4().hex, trace_id=uuid4().hex, metadata={"outcome": "completed"})
    at, link, attempt = datetime.now(UTC), uuid4(), uuid4()
    request = EvaluationInput.from_response(case(), response, identity="server-issued", at=at, accounting_id=link,
                                            attempt_id=attempt)
    assert request.actual_model is None and request.outcome == "completed"
    assert request.attempt_id == attempt and request.accounting_id == link
    assert request.request_id == response.request_id and request.trace_id == response.trace_id
    response.reported_model = "native-r1"
    summary = evaluator().evaluate(EvaluationInput.from_response(case(), response, identity="observed", at=at))
    assert summary.actual_model.native_model == "native-r1" and summary.metrics[0].score == 0


def test_stream_terminal_outcome_and_synthetic_origin_guard():
    chunk = ProviderResponseChunk(terminal=True, outcome="truncated", provider="anthropic", model="fallback",
                                  reported_model="native-model")
    request = EvaluationInput.from_stream(case(), "partial", chunk, identity="fixture", at=datetime.now(UTC),
                                          provenance="synthetic_fixture")
    assert request.mode == "stream" and request.outcome == "truncated"
    assert request.actual_model.native_model == "native-model"
    with pytest.raises(ValidationError):
        local_input(case(), attempt_id=uuid4())


def test_multiple_references_invalid_shape_and_unknown_evaluator():
    record = case(reference={"type": "text", "accepted": ["first", "alternative"]})
    assert len(record.reference.accepted) == 2
    with pytest.raises(ValidationError):
        case(reference={"type": "text", "accepted": ["same", "same"]})
    result = LocalEvaluator({}, evaluator=Versioned(id="future-evaluator")).evaluate(local_input(record))
    assert result.metrics[0].reason == "evaluator_unsupported"
