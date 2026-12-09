from datetime import timedelta
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from llm_cost_router.router.latency_prediction import predict_latency
from llm_cost_router.router.prediction_evidence import Cohort, EvidenceBook, LatencyObservation
from test_prediction_evidence import CONTEXT, KEY, NOW, cohort, observation, snapshot


def row(i, **data):
    return observation(LatencyObservation, i, **{"target": "adapter_completion", **data})


def latency(*items, target="adapter_completion", mode="unary", task=None, input_estimate=None):
    with patch("socket.socket", side_effect=AssertionError("network")):
        return predict_latency(KEY, mode, target, cohort(*items, mode=mode), at=NOW, task=task, input_estimate=input_estimate)


def test_median_and_p95_with_correct_measured_population():
    data = [row(i, milliseconds=i * 90) for i in range(1, 21)]
    fail = [row(21, milliseconds=10000, outcome="timeout"), row(22, outcome="cancelled"),
            row(23, milliseconds=700, outcome="truncated"), row(32, milliseconds=500), row(0, milliseconds=1)]
    result = latency(*data, *fail)
    assert result.status == "synthetic" and result.method == "recent_completed_median" and result.unit == "ms"
    assert (result.median_ms, result.empirical_p95_ms) == (945, 1710)
    assert result.evidence.used == 20 and result.evidence.stale == result.evidence.not_yet_observed == 1
    assert result.evidence.filtered == 3 and result.evidence.missing_values == 1
    assert {o.outcome: o.count for o in result.evidence.outcomes}["timeout"] == 1


def test_failure_and_cold_start_never_fake_duration():
    old = latency(row(31, milliseconds=500))
    assert old.median_ms is None and "no_fresh_evidence" in old.limitations
    short = latency(*(row(i, milliseconds=0) for i in range(1, 5)))
    assert short.median_ms is None and short.evidence.used == 4
    result = latency(*(row(i, milliseconds=0) for i in range(1, 6)))
    assert result.median_ms == 0 and result.empirical_p95_ms is None
    assert "insufficient_samples_for_p95" in result.limitations
    cold = predict_latency(KEY, "unary", "gateway_foreground", Cohort("not_configured"), at=NOW)
    assert cold.status == "unknown" and cold.median_ms is None


def test_stream_duration_does_not_predict_first_delta_and_exact_identity():
    data = [row(i, milliseconds=250, mode="stream", target="stream_completion") for i in range(1, 7)]
    assert latency(*data, mode="stream", target="stream_completion").median_ms == 250
    unknown = latency(*data, mode="stream", target="first_delta")
    assert unknown.status == "unknown" and unknown.median_ms is None and "first_delta_unobserved" in unknown.limitations
    assert latency(*data, target="first_delta").status == "unsupported"
    assert latency(*data, mode="unary").status == "unknown"
    other = KEY.model_copy(update={"native_model": "other-model"})
    with pytest.raises(ValueError, match="scope"):
        predict_latency(other, "stream", "stream_completion", cohort(*data, mode="stream"), at=NOW)


def test_operator_priors_are_not_taken_from_model_metadata_and_real_can_be_attested():
    view = EvidenceBook(snapshot(*(row(i, milliseconds=800, origin="real") for i in range(1, 6)), origin="real"))
    estimate = predict_latency(KEY, "unary", "adapter_completion", view.for_model(KEY, "unary", CONTEXT), at=NOW)
    assert estimate.status == "historical" and estimate.evidence.origin == "real"
    assert estimate.median_ms == 800 and not hasattr(estimate, "operator_prior")
    with pytest.raises(ValueError, match="cohort"):
        Cohort("loaded", "real", (row(1),))


@pytest.mark.parametrize("kwargs", [{"milliseconds": -1}, {"milliseconds": float("nan")}, {"milliseconds": True},
                                      {"target": "first_delta"}, {"target": "bogus"}])
def test_input_validation(kwargs):
    with pytest.raises(ValidationError):
        row(1, **kwargs)


def test_timing_lookahead_excludes_holdout_itself():
    dates = [row(i, milliseconds=800) for i in range(1, 9)]
    result = predict_latency(KEY, "unary", "adapter_completion", cohort(*dates), at=NOW - timedelta(days=3))
    assert result.evidence.used == 5 and result.evidence.not_yet_observed == 3 and result.median_ms == 800
