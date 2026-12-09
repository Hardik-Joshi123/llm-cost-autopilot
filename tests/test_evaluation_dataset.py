from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.evaluation.contracts import EvaluationCase
from llm_cost_router.evaluation.dataset import load_corpus, read_protected_inputs, split_manifest, validate_case
from scripts.validate_evaluation_dataset import manifests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/evaluation/b12-v1"


def read_corpus():
    return load_corpus(DATA / "cases.jsonl", DATA / "responses.jsonl", protected=read_protected_inputs(ROOT))


def test_corpus_is_reproducible_and_protects_existing_assets():
    import json

    corpus = read_corpus()
    output = manifests(corpus)
    for name, artifact in output.items():
        assert artifact == json.loads((DATA / name).read_text(encoding="utf-8"))
    assert len(corpus.cases) == len({case.family for case in corpus.cases})
    assert {row.language for row in corpus.cases} == {"en", "es", "hi", "hi-Latn", "mixed"}
    assert len({row.category for row in corpus.cases}) == 14
    assert any(row.request.messages for row in corpus.cases)
    assert any(row.reference is None for row in corpus.cases)
    assert len(split_manifest(corpus.cases)["challenge"]) > 10
    assert {row.kind for row in corpus.fixtures} == {"positive", "negative", "partial", "challenge"}
    assert corpus.protected_inputs == 370


@pytest.mark.parametrize("change", [
    {"category": "invented"}, {"provenance": "unknown"}, {"reference": {"type": "unknown"}},
    {"rubric": {"id": "r", "metrics": [{"id": "exact"}, {"id": "exact"}]}},
])
def test_invalid_contract_fields(change):
    row = read_corpus().cases[0].model_dump()
    with pytest.raises(ValidationError):
        EvaluationCase.model_validate({**row, **change})


@pytest.mark.parametrize("ref", [
    {"type": "number", "expected": "1/0"}, {"type": "number", "expected": "6 m"},
    {"type": "json", "expected": '{"a":true}', "fields": [{"key": "a", "type": "number"}]},
    {"type": "json", "expected": '{"a":1,"a":1}'}, {"type": "text", "accepted": ["PRIVATE_LABEL"]},
])
def test_invalid_annotations_are_rejected(ref):
    row = read_corpus().cases[0].model_dump()
    metric = {"number": "numeric", "json": "json_content", "text": "exact"}[ref["type"]]
    sample = EvaluationCase.model_validate({**row, "request": {"prompt": "The class is PRIVATE_LABEL."}, "reference": ref,
                                           "source_supplies_answer": False, "rubric": {"id": "r", "metrics": [{"id": metric}]}})
    with pytest.raises(ValueError):
        validate_case(sample)


def test_exact_and_near_protected_overlap():
    corpus = read_corpus()
    target = next(row for row in corpus.cases if row.id == "math-juice-share")
    assert target.request.prompt is not None
    protected = CompletionRequest(prompt=target.request.prompt.replace("canteen", "cafeteria"))
    with pytest.raises(ValueError, match="protected"):
        load_corpus(DATA / "cases.jsonl", DATA / "responses.jsonl", protected=(protected,))


def test_duplicate_family_and_unexpected_fixtures(tmp_path):
    import json

    source = DATA / "cases.jsonl"
    rows = source.read_text(encoding="utf-8").splitlines()
    left, right = (json.loads(line) for line in rows[:2])
    right["family"] = left["family"]
    local = tmp_path / "cases.jsonl"
    local.write_text("\n".join((rows[0], json.dumps(right), *rows[2:])), encoding="utf-8")
    with pytest.raises(ValueError, match="semantic family"):
        load_corpus(local, DATA / "responses.jsonl")

    local = tmp_path / "responses.jsonl"
    local.write_text('{"id":"bad","id":"duplicate"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="row 1"):
        load_corpus(source, local)
