from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
from unittest.mock import Mock, patch

import joblib
import pytest
from pydantic import ValidationError
from scipy.sparse import issparse

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.analysis import analyze_request
from llm_cost_router.classifier.dataset import SplitManifest, load_dataset, partition
from llm_cost_router.classifier.request_features import extract_features
from llm_cost_router.classifier.supervised import (
    LABELS, MODEL_FILE, STRUCTURED_FIELDS, TARGETS, accepted, load_shadow, load_trusted_bundle,
    model_input, ranked_predictions,
)
from llm_cost_router.classifier.train_supervised import TrainingConfig, measures, pipeline, train

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/classifier/b09-v1"
MODELS = ROOT / "data/classifier/models"


@pytest.fixture(scope="module")
def persisted():
    return load_trusted_bundle(MODELS, "b09-v1")


@pytest.mark.parametrize("invalid", [
    {"model_version": "../model"}, {"seed": -1}, {"vocabulary": 9000}, {"max_iter": 0},
    {"tolerance": float("nan")}, {"regularization_c": 0},
])
def test_training_configuration_rejects_invalid_values(invalid):
    with pytest.raises(ValidationError):
        TrainingConfig.model_validate(invalid)


def test_feature_shape_missing_values_and_context_policy():
    request = CompletionRequest(messages=[
        {"role": "system", "content": "Return JSON"}, {"role": "assistant", "content": "PRIVATE-HISTORY"},
        {"role": "user", "content": "यह उत्तर छोटा करें", "name": "n" * 4097},
    ])
    result = analyze_request(request)
    item = model_input(request, result.features)
    columns = dict(zip(STRUCTURED_FIELDS, item.numeric, strict=True))
    assert columns["estimate_missing"] == 1 and columns["log_estimated_input"] == 0
    assert columns["system_messages"] == columns["assistant_messages"] == 1
    assert "PRIVATE-HISTORY" not in item.directive and item.directive == "यह उत्तर छोटा करें"
    assert not {"primary", "taxonomy", "tier", "score", "source", "category"}.intersection(columns)
    assert model_input(request, result.features) == item


@pytest.mark.parametrize("candidate", ["structured", "text", "combined"])
def test_train_only_sparse_transform_and_held_out_vocabulary(candidate):
    rows = [CompletionRequest(prompt=p) for p in ("calculate 8 + 6", "write a note", "translate this", "propose a plan")]
    data = [model_input(r, extract_features(r)) for r in rows]
    estimator = pipeline(candidate, "category", TrainingConfig(vocabulary=110))
    estimator.fit(data, ["mathematics", "creative_generation", "translation", "planning_design"])
    features = estimator.named_steps["features"]
    withheld = CompletionRequest(prompt="ΩЖΩЖΩЖ")
    transformed = features.transform([model_input(withheld, extract_features(withheld))])
    assert issparse(transformed)
    assert len(ranked_predictions(estimator, data)) == 4
    if candidate != "structured":
        fitted = dict(features.transformer_list)["text"].named_steps["tfidf"]
        assert all("ω" not in term and "ж" not in term for term in fitted.vocabulary_)


def test_metric_arithmetic_unknown_complexity_and_ordinal_errors():
    result = measures("complexity", ["low", "high", "medium", "high", None],
                      ["high", "low", "medium", "abstained", "medium"])
    assert result["accuracy"] == 0.25 and result["coverage"] == 0.75
    assert result["ordinal_mae"] == pytest.approx(4 / 3)
    assert (result["low_to_high"], result["high_to_low"], result["unlabelable"]) == (1, 1, 1)
    assert result["predictions_on_unlabelable"] == 1
    assert result["per_class"]["medium"] == {"precision": 1, "recall": 1, "f1": 1, "support": 1}
    assert result["confusion_matrix"][0][2] == 1 and result["confusion_matrix"][2][-1] == 1
    assert measures("category", ["unknown"], ["unknown"])["accuracy"] == 1
    assert measures("complexity", [None], ["abstained"])["accuracy"] is None


def test_small_training_has_validation_candidates_and_real_baselines():
    rows, sha = load_dataset(DATA / "examples.jsonl")
    split = SplitManifest.model_validate_json((DATA / "splits.json").read_bytes())
    subsets = {}
    for name, examples in partition(rows, split, sha).items():
        # Keep all labels while avoiding a full retraining in ordinary pytest.
        small = [item for label in LABELS["category"] for item in [r for r in examples if r.category == label][:2]]
        additional = next(item for item in examples if item.complexity == "high")
        if additional not in small:
            small.append(additional)
        subsets[name] = small
    _, scores = train(subsets, TrainingConfig(vocabulary=125))
    for target in TARGETS:
        result = scores["targets"][target]
        assert {row["name"] for row in result["validation_candidates"]} == {"structured", "text", "combined"}
        assert set(result["held_out"]) == {"selected", "selected_raw", "dummy", "b08_heuristic"}
        assert result["held_out"]["selected"]["eligible"] > 0


def test_actual_artifact_deterministic_local_inference_and_abstention(persisted):
    request = CompletionRequest(prompt="Design a distributed scheduler with two independent leader leases.")
    analysis = analyze_request(request)
    with patch("socket.socket", side_effect=AssertionError("network")):
        result = persisted.predict(request, analysis.features, analysis.task.primary, analysis.complexity.level)
        repeat = persisted.predict(request, analysis.features, analysis.task.primary, analysis.complexity.level)
    assert result.model_dump(exclude={"latency_ms"}) == repeat.model_dump(exclude={"latency_ms"})
    assert result.model_version == "b09-v1" and 0 <= result.category_probability <= 1
    assert 0 <= result.complexity_probability <= 1
    assert "category_probability" not in result.diagnostics()
    no_turn = CompletionRequest(messages=[{"role": "assistant", "content": "Undisclosed finished answer"}])
    missing = persisted.predict(no_turn, extract_features(no_turn), "unknown", "unknown")
    assert missing.status == "abstained" and missing.category is None and missing.complexity is None
    assert missing.category_abstention == missing.complexity_abstention == "no_actionable_text"
    item = model_input(request, analysis.features)
    assert accepted(item, 0.16, 0.2) == "below_validation_threshold"
    assert accepted(item, 0.2, 0.2) is None

    with pytest.raises(ValueError, match="shape"):
        ranked_predictions(replace(persisted, estimators={"category": Mock(classes_=[])}).estimators["category"], [item])


@pytest.mark.parametrize("changed", ["taxonomy", "numeric_order", "runtime", "artifact_version", "checksum", "classes", "missing"])
def test_incompatible_or_corrupted_bundle_rejects_before_deserialization(tmp_path, monkeypatch, changed):
    dest = tmp_path / "b09-v1"
    shutil.copytree(MODELS / "b09-v1", dest)
    manifest_path = dest / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if changed == "checksum":
        path = dest / MODEL_FILE
        data = path.read_bytes()
        path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    elif changed == "classes":
        manifest["targets"]["category"]["classes"][0] = "rogue"
    elif changed == "missing":
        manifest_path.unlink()
    else:
        manifest[changed] = {"numeric_order": ["wrong"], "runtime": {}, "taxonomy": "future", "artifact_version": "future"}[changed]
    if changed != "missing":
        manifest_path.write_text(json.dumps(manifest))
    operation = Mock(side_effect=AssertionError("deserialization happened"))
    monkeypatch.setattr(joblib, "load", operation)
    assert load_shadow(tmp_path, "b09-v1") is None
    operation.assert_not_called()


def test_path_rejection_and_bundle_digest(persisted, monkeypatch):
    assert sha256((MODELS / "b09-v1" / MODEL_FILE).read_bytes()).hexdigest() == persisted.manifest.artifact_sha256
    operation = Mock()
    monkeypatch.setattr(joblib, "load", operation)
    for path in ("../b09-v1", "https://localhost/model", "C:/untrusted/file"):
        assert load_shadow(MODELS, path) is None
    assert load_shadow(MODELS, "missing-model") is None
    operation.assert_not_called()
