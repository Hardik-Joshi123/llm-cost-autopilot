from datetime import UTC, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from llm_cost_router.evaluation.contracts import Versioned
from llm_cost_router.evaluation.judge import JUDGE_METHOD, JudgeAssessment, JudgeScore
from llm_cost_router.evaluation.registry import LOCAL_EVALUATOR
from llm_cost_router.evaluation.thresholds import Requirement, ThresholdPolicy, decide_quality
from test_evaluation_metrics import evaluate
from test_judge_evaluation import candidate


def condition(*, judge=False, minimum="4", required=True, comparison="minimum_score", metric=None, **changes):
    return Requirement.model_validate({
        "id": "judge-check" if judge else "local-check", "method": JUDGE_METHOD if judge else LOCAL_EVALUATOR.identity,
        "rubric": Versioned(id="rubric-fixture", version="2") if judge else Versioned(id="rubric-k", version="2"),
        "metric": Versioned(id=metric or ("relevance" if judge else "numeric")),
        "comparison": comparison, "limit": minimum, "required": required, **changes,
    })


def assessment(score=None, *, version="2", status="evaluated"):
    model = candidate().requested
    return JudgeAssessment(
        rubric=Versioned(id="rubric-fixture", version=version), status=status, reason="fixture",
        requested_judge=model, observed_judge=model, evaluated_model=model, independence="self_judging",
        reference_origin=None, outcome="completed", mode="unary", population="controlled", policy=Versioned(id="fixture"),
        at=datetime.now(UTC), provenance="synthetic_fixture",
        scores=() if score is None else (JudgeScore(dimension="relevance", score=score),),
    )


@pytest.mark.parametrize(("score", "expected"), [(4, "passed"), (3, "failed"), (None, "indeterminate")])
def test_scaling_equality_missing_and_incompatible(score, expected):
    policy = ThresholdPolicy(id="policy", requirements=(condition(judge=True),))
    decision = decide_quality(policy, judge=assessment(score))
    assert decision.status == expected
    assert decide_quality(policy, judge=assessment(5, version="1")).requirements[0].state == "incompatible"
    assert decide_quality(policy, judge=assessment(status="invalid_output")).status == "indeterminate"
    assert decide_quality(policy, requested=False).status == "not_evaluated"
    assert decide_quality(policy, applicable=False).status == "not_applicable"


@pytest.mark.parametrize("value", ["NaN", "Infinity", "6", "-1", "0", True, 1.2])
def test_invalid_ordinal_threshold(value):
    with pytest.raises(ValidationError):
        condition(judge=True, minimum=value)


def test_maximum_error_and_legitimate_zero():
    policy = ThresholdPolicy(id="policy", requirements=(condition(comparison="maximum_error", minimum="0.1"),))
    actual = evaluate("numeric", "1.1", {"type": "number", "expected": "1"})
    assert decide_quality(policy, local=actual).status == "passed"
    rejected = evaluate("numeric", "1.11", {"type": "number", "expected": "1"})
    assert decide_quality(policy, local=rejected).status == "failed"
    zero = evaluate("numeric", "2", {"type": "number", "expected": "1"})
    gate = ThresholdPolicy(id="policy", requirements=(condition(minimum="0"),))
    assert decide_quality(gate, local=zero).requirements[0].observed == Decimal(0)


def test_required_local_failure_has_precedence_over_high_judge_score():
    actual = evaluate("numeric", "16", {"type": "number", "expected": "15"})
    policy = ThresholdPolicy(id="policy", requirements=(
        condition(minimum=None, comparison="must_pass"), condition(judge=True),
    ))
    decision = decide_quality(policy, local=actual, judge=assessment(5))
    assert decision.status == "failed" and decision.conflicting_requirements
    assert [item.state for item in decision.requirements] == ["failed", "passed"]


def test_optional_incompatible_and_no_semantic_inference():
    actual = evaluate("json_syntax", '{"value":8}')
    policy = ThresholdPolicy(id="policy", requirements=(
        condition(metric="json_syntax", minimum=None, comparison="must_pass"), condition(judge=True, required=False),
    ))
    decision = decide_quality(policy, local=actual)
    assert decision.status == "passed" and decision.requirements[1].state == "missing"
    with pytest.raises(ValidationError):
        condition(metric="rouge_l", comparison="must_pass", minimum=None)
    with pytest.raises(ValidationError):
        condition(metric="semantic", minimum="1")


def test_partial_and_policy_fingerprint():
    record = {"type": "number", "expected": "14"}
    actual = evaluate("numeric", "14", record).model_copy(update={"status": "partial"})
    a = ThresholdPolicy(id="same", requirements=(condition(minimum="1"),), partial="require_complete")
    b = ThresholdPolicy(id="same", requirements=(condition(minimum="1.00"),), partial="require_complete")
    permissive = ThresholdPolicy(id="same", requirements=a.requirements)
    assert a.fingerprint == b.fingerprint != permissive.fingerprint
    assert decide_quality(a, local=actual).status == "indeterminate"
    assert decide_quality(permissive, local=actual).status == "passed"
