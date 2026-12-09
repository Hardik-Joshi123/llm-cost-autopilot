import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.router.policy import RoutingPolicy
from llm_cost_router.router.policy_config import MAX_POLICY_BYTES, load_operator_policy


def document(**overrides):
    return {
        "version": "routing-policy-document-v1", "active_policy": "policy-a",
        "policies": [{"id": "policy-a", "weights": {"cost": 5}, **overrides}],
    }


def test_presets_load_and_policy_resolution_is_immutable(tmp_path):
    sample = Path(__file__).resolve().parents[1] / "config" / "intelligent-routing.example.json"
    path = tmp_path / "policy.json"
    body = json.loads(sample.read_text(encoding="utf-8"))
    for name in ("balanced", "cost-first", "quality-first", "latency-first"):
        body["active_policy"] = name
        path.write_text(json.dumps(body), encoding="utf-8")
        policy = load_operator_policy(path, MODEL_REGISTRY)
        assert policy.id == name
        with pytest.raises(ValidationError):
            policy.weights.cost = 0
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert tuple(pool.map(lambda _: policy.fingerprint, range(4))) == (policy.fingerprint,) * 4


def test_decimal_and_alias_canonical_fingerprint():
    data = {"id": "policy-a", "weights": {"cost": 5}, "allow": ("gpt-4o", "gpt-4o-mini")}
    first = RoutingPolicy.model_validate(data)
    equivalent = RoutingPolicy.model_validate({**data, "weights": {"cost": "5.00"}, "allow": data["allow"][::-1]})
    different = RoutingPolicy.model_validate({**data, "max_foreground_cost": "0.0025"})
    assert first.fingerprint == equivalent.fingerprint != different.fingerprint


def test_equivalent_zero_quality_anchors_and_scale_have_same_fingerprint():
    data = {
        "id": "quality-anchor", "weights": {"quality": 1},
        "quality_method": {"method": "rubric", "evaluator": "test", "reference": "test", "selection": "documented_all",
                           "scale_min": 0.0, "scale_max": 1.0},
    }
    positive = RoutingPolicy.model_validate(data)
    data["quality_method"]["scale_min"] = -0.0
    negative = RoutingPolicy.model_validate({**data, "quality": {"lower": "-0.00", "upper": "1.0"}})
    assert positive.fingerprint == negative.fingerprint


@pytest.mark.parametrize("extra", [
    {"unknown": True}, {"allow": ["arbitrary-model"]}, {"deny": ["arbitrary-model"]},
    {"allow": ["gpt-4o"], "deny": ["gpt-4o"]}, {"weights": {"cost": 0}},
    {"currency": "EUR"}, {"latency_target": "wall-clock"}, {"quality_method": {"method": "bad"}},
    {"min_quality": "0.8"}, {"max_foreground_cost": "-1"}, {"max_latency_ms": "NaN"},
    {"missing": "impute"}, {"cold_start": "guess"},
])
def test_rejects_invalid_policy(tmp_path, extra):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(document(**extra)), encoding="utf-8")
    with pytest.raises(ValueError):
        load_operator_policy(path, MODEL_REGISTRY)


@pytest.mark.parametrize("text", [
    '{"policies":[],"policies":[]}', '!!python/object/apply:os.system ["UNSAFE"]',
    '{"version":"invalid","active_policy":"a","policies":[]}', " " * (MAX_POLICY_BYTES + 1),
], ids=["duplicate-key", "executable-yaml", "wrong-version", "oversized"])
def test_document_rejects_duplicates_non_json_and_excess_data(tmp_path, text):
    path = tmp_path / "policy.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_operator_policy(path, MODEL_REGISTRY)
