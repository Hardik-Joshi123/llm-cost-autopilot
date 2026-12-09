from decimal import Decimal
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.router.policy import Bounds, RoutingPolicy, Weights
from llm_cost_router.router.ranking import Selection, rank_candidates, utility
from scripts.evaluate_candidate_predictions import METHOD
from test_candidate_profiles_gateway import fixture_profiles


def policy(**kwargs):
    return RoutingPolicy.model_validate({"id": "workload-policy", "weights": {"cost": 55, "latency": 20, "quality": 40},
                                         "quality_method": METHOD, **kwargs})


def sample():
    batch = fixture_profiles(CompletionRequest(prompt="Test routing."))
    a, b, c, d = batch.candidates
    mapped = []
    for row, cost, delay, score in zip((a, b, c), (".001", ".004", ".012"), (800, 1200, 2200), (.75, .88, .97), strict=True):
        mapped.append(row.model_copy(update={
            "cost": a.cost.model_copy(update={"identity": row.eligibility.identity, "foreground_estimate": Decimal(cost)}),
            "latency": (a.latency[0].model_copy(update={"identity": row.eligibility.identity, "median_ms": delay}),),
            "quality": a.quality.model_copy(update={"identity": row.eligibility.identity, "score": score}),
        }))
    return batch.model_copy(update={"candidates": (*mapped, d)})


def rank(batch=None, active=None, *, origin=True, mode="unary"):
    batch = batch or sample()
    anchor = next(row.eligibility for row in batch.candidates if row.eligibility.alias == "a")
    return rank_candidates(batch, active or policy(), mode=mode, legacy=Selection(alias=anchor.alias, identity=anchor.identity),
                           experimental_synthetic=origin)


def with_profile(batch, index, **changes):
    rows = list(batch.candidates)
    rows[index] = rows[index].model_copy(update=changes)
    return batch.model_copy(update={"candidates": tuple(rows)})


@pytest.mark.parametrize("weights", [{"cost": 0}, {"cost": "-1"}, {"cost": "NaN"}, {"cost": "Infinity"}, {"cost": 0.1},
                                    {"cost": True}, {"cost": "1e-10000"}])
def test_reject_invalid_weights(weights):
    with pytest.raises(ValidationError):
        Weights.model_validate(weights)


@pytest.mark.parametrize("values", [
    {"lower": "1.0", "upper": "1"}, {"lower": 4, "upper": 2}, {"lower": "NaN", "upper": 2},
])
def test_reject_invalid_anchors(values):
    with pytest.raises(ValidationError):
        Bounds.model_validate(values)


@pytest.mark.parametrize(("objective", "first", "second"), [
    ("cost", 2, 8), ("latency", 2, 8), ("quality", 8, 2),
])
def test_utility_direction_and_clamping(objective, first, second):
    assert utility(objective, Decimal(first), Decimal(0), Decimal(10)) == Decimal(".8")
    assert utility(objective, Decimal(second), Decimal(0), Decimal(10)) == Decimal(".2")
    assert utility(objective, Decimal(300), Decimal(0), Decimal(10)) == (1 if objective == "quality" else 0)


def test_exact_worked_ranking_weights_and_contributions():
    batch = sample()
    original = batch.model_dump_json()
    with patch("socket.socket", side_effect=AssertionError("network")):
        result = rank(batch)
    assert batch.model_dump_json() == original
    assert result.selected.alias == "a"
    scores = {row.eligibility.alias: row for row in result.candidates}
    a = scores["a"]
    assert a.score == Decimal(".842753623188")
    assert scores["b"].score == Decimal(".793043478261")
    assert scores["c"].score == Decimal(".575072463768")
    assert 0 <= a.score <= 1
    assert (sum(trace.weighted for trace in a.objectives) / Decimal(115)).quantize(Decimal(".000000000001")) == a.score
    assert scores["d"].status == "unrankable" and scores["d"].score is None
    assert rank(batch, policy(weights={"cost": 1, "latency": 1, "quality": 100})).selected.alias == "c"


def test_hard_exclusions_cannot_compete():
    batch = sample()
    a, b, c, _ = batch.candidates
    batch = with_profile(batch, 0, eligibility=a.eligibility.model_copy(update={"readiness": "configuration_missing"}))
    batch = with_profile(batch, 1, eligibility=b.eligibility.model_copy(update={"state": "excluded"}))
    from llm_cost_router.models.capabilities import ProviderCapability as Cap
    batch = with_profile(batch, 2, eligibility=c.eligibility.model_copy(update={
        "state": "uncertain", "explicit_capabilities": (Cap.STREAMING,),
        "effective_capabilities": tuple(x for x in c.eligibility.effective_capabilities if x != Cap.STREAMING),
    }))
    result = rank(batch)
    assert result.selected is None
    assert all(row.score is None for row in result.candidates)
    assert "required_capability_unverified" in result.candidates[2].reasons


def test_exact_monetary_threshold_and_incompatible_scopes():
    batch = sample()
    strict = rank(batch, policy(max_foreground_cost=".00099999999999999999999999999999999"))
    assert strict.selected is None and strict.candidates[0].constraints[0].state == "failed"
    equal = rank(batch, policy(max_foreground_cost=".001"))
    assert equal.selected.alias == "a"
    bad = with_profile(batch, 0, cost=batch.candidates[0].cost.model_copy(update={"currency": "EUR"}))
    result = rank(bad)
    assert result.selected.alias == "b" and result.candidates[0].objectives[0].unavailable == "currency_or_scope_incompatible"
    assert result.candidates[0].score is None


def test_incompatible_quality_and_latency_pair_are_not_compared():
    batch = sample()
    wrong_q = batch.candidates[0].quality.model_copy(update={"evaluation": METHOD.model_copy(update={"scale_max": 5})})
    batch = with_profile(batch, 0, quality=wrong_q)
    wrong_l = batch.candidates[1].latency[0].model_copy(update={"target": "gateway_foreground"})
    batch = with_profile(batch, 1, latency=(wrong_l,))
    result = rank(batch)
    assert result.selected.alias == "c"
    assert result.candidates[0].objectives[-1].unavailable == "quality_method_incompatible"
    assert result.candidates[1].objectives[1].unavailable == "latency_target_incompatible"
    assert [item.score for item in result.candidates[:2]] == [None, None]
    with pytest.raises(ValidationError):
        policy(missing="per_candidate_weight_normalization")


def test_mandatory_unknown_does_not_trigger_fallback_and_synthetic_gate():
    batch = sample()
    unavailable = rank(batch, policy(min_quality=".50"), origin=False)
    assert unavailable.status == "blocked" and unavailable.selected is None
    assert "mandatory_threshold_unavailable" in unavailable.candidates[0].reasons
    cold = rank(batch, origin=False)
    assert cold.status == "cold_start" and cold.selected.alias == "a"
    assert all(row.score is None for row in cold.candidates)
    assert rank(batch, policy(cold_start="reject"), origin=False).status == "blocked"


def test_context_uncertainty_and_deterministic_permutation():
    from llm_cost_router.router.eligibility import EligibilityIssue
    batch = sample()
    a, b, _, _ = batch.candidates
    changed = with_profile(batch, 0, eligibility=a.eligibility.model_copy(update={
        "state": "uncertain", "uncertainty": (EligibilityIssue(code="context_limit_unknown"),),
    }))
    assert rank(changed).selected.alias == "a"
    assert rank(changed, policy(allow_unknown_context=False)).selected.alias == "b"
    copying = with_profile(batch, 1, cost=a.cost.model_copy(update={"identity": b.eligibility.identity}),
                           latency=(a.latency[0].model_copy(update={"identity": b.eligibility.identity}),),
                           quality=a.quality.model_copy(update={"identity": b.eligibility.identity}))
    reverse = copying.model_copy(update={"candidates": tuple(reversed(copying.candidates))})
    decision = rank(copying)
    assert decision == rank(reverse)
    assert decision.selected.alias == "a" and "stable_identity_tie_break" in decision.reason_codes
    assert dict((row.eligibility.alias, row.rank) for row in decision.candidates)["b"] == 2
