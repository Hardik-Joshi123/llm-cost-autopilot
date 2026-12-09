from unittest.mock import patch

import pytest
from pydantic import ValidationError

from llm_cost_router.router.prediction_evidence import Cohort, EvidenceBook, QualityMethod, QualityObservation
from llm_cost_router.router.quality_prediction import predict_quality
from test_prediction_evidence import CONTEXT, KEY, NOW, cohort, observation, snapshot

JUDGE = QualityMethod(method="synthetic-paired-v1", evaluator="judge-v1", reference="ref-v1",
                      scale_min=0, scale_max=1, selection="selective")


def row(i, **overrides):
    return observation(QualityObservation, i, **{"method": JUDGE, **overrides})


def quality(*data, **kwargs):
    with patch("socket.socket", side_effect=AssertionError("network")), patch(
        "llm_cost_router.verification.verifier.verify_response", side_effect=AssertionError("judge call"),
    ):
        return predict_quality(KEY, "unary", cohort(*data), at=NOW, **kwargs)


def test_same_model_same_method_task_counts_and_metadata():
    rows = [row(i, score=score, task="extraction", input_size="small") for i, score in enumerate((0, .6, .78, .9, 1), 1)]
    other = row(10, score=.99, task="extraction", input_size="small",
                identity=KEY.model_copy(update={"native_model": "other"}))
    result = quality(*rows, other, task="extraction", input_estimate=100)
    assert result.score == .78 and result.evaluation == JUDGE
    assert result.status == "synthetic" and result.evidence.used == result.evidence.matched == 5
    assert result.evidence.segment == "task_and_size" and result.evidence.task == "extraction"
    assert "selective_verification_population" in result.limitations
    different = quality(*rows, task="translation", input_estimate=100)
    assert different.score is None and different.evidence.used == 0


def test_incompatible_scales_evaluators_or_reference_never_combined():
    prior = [row(i, score=.78) for i in range(1, 6)]
    mismatches = [JUDGE.model_copy(update=patch) for patch in (
        {"scale_max": 5}, {"reference": "ref-v2"}, {"evaluator": "judge-v2"}, {"method": "other"},
    )]
    for method in mismatches:
        extra = row(12, score=.82, method=method)
        compared = quality(*prior, extra)
        assert compared.score is None and "incompatible_evaluation_methods" in compared.limitations
        matched = quality(*prior, extra, expected_method=JUDGE)
        assert matched.score == .78 and "other_evaluation_methods_excluded" in matched.limitations
        assert matched.evidence.used == 5 and matched.evidence.matched == 6


def test_missing_method_evaluator_or_score_keeps_genuine_zero():
    zeros = [row(i, score=0.0) for i in range(1, 6)]
    rejected = [
        row(7, score=.99, method=None), row(8, score=.99, method=JUDGE.model_copy(update={"evaluator": None})),
        row(9, score=.99, method=JUDGE.model_copy(update={"reference": None})), row(10),
        row(11, score=.99, outcome="timeout"), row(12, outcome="cancelled"), row(31, score=.99),
    ]
    result = quality(*zeros, *rejected)
    assert result.score == 0.0 and result.evidence.used == 5
    assert result.evidence.missing_values == 2 and result.evidence.filtered == 6 and result.evidence.stale == 1
    assert "evaluation_identity_unavailable" in result.limitations
    assert quality(*zeros[:4]).score is None
    assert quality(rejected[-1]).limitations == ("no_fresh_evidence",)


def test_real_provenance_unknown_priors_and_candidate_only_history():
    view = EvidenceBook(snapshot(*(row(i, score=.7, origin="real") for i in range(1, 6)), origin="real"))
    value = predict_quality(KEY, "unary", view.for_model(KEY, "unary", CONTEXT), at=NOW)
    assert value.status == "historical" and value.score == .7
    assert value.evidence.origin == "real"
    cold = predict_quality(KEY, "unary", Cohort("source_unavailable"), at=NOW)
    assert cold.score is None and cold.evaluation is None and cold.limitations == ("source_unavailable",)


@pytest.mark.parametrize("score", [-.1, 1.1, float("inf"), float("nan"), True])
def test_invalid_quality_ranges(score):
    with pytest.raises(ValidationError):
        row(1, score=score)
