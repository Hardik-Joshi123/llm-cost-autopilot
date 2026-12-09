from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.benchmarking.metrics import load_workload
from llm_cost_router.classifier.dataset import (
    Example, SplitManifest, audit, coverage_flags, dataset_bytes, distribution, load_dataset, parse_source, partition, split_dataset,
)
from scripts.build_request_dataset import build

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/classifier"
BENCHMARK = ROOT / "benchmarks/fixtures/baseline-v1.json"


def example(text="Describe the alarm sound", **changes):
    return Example.model_validate({
        "id": "one", "group": "one", "request": {"prompt": text}, "category": "question_answering",
        "provenance": "codex-synthetic-author-v1", "language": "en", "complexity": "low", **changes,
    })


@pytest.mark.parametrize("changes", [
    {"category": "tier-1"}, {"complexity": "expert"}, {"provenance": None}, {"language": "ar"},
    {"secondary": ["question_answering"]}, {"mixed": True}, {"tags": ["alternative"]},
    {"request": {"prompt": ""}}, {"request": {"messages": [{"role": "tool", "content": "value"}]}},
    {"request": {"prompt": "Hello", "category": "comparison"}},
    {"request": {"prompt": "Hello", "model_path": "private"}},
    {"category": "unknown"}, {"complexity": None},
])
def test_invalid_examples(changes):
    with pytest.raises(ValidationError):
        example(**changes)


def test_duplicate_id_case_and_whitespace_and_conflict_audit():
    with pytest.raises(ValueError, match="Duplicate sample IDs"):
        audit([example(), example()], [])
    with pytest.raises(ValueError, match="Duplicate request"):
        audit([example(), example(" describe  the alarm SOUND ", id="two")], [])
    with pytest.raises(ValueError, match="Conflicting labels"):
        audit([example(), example("Describe the alarm sound", id="two", complexity="medium")], [])
    with pytest.raises(ValueError, match="Numeric variant"):
        audit([example("Compute 1024 multiplied by 567"), example("Compute 2 multiplied by 567", id="two", group="two")], [])


def test_near_duplicates_need_a_shared_family():
    a = example("Explain how the fictional ceramic clock preserves its winding mechanism during a cold night.")
    b = example("Explain how the fictional ceramic clock preserves its winding mechanism during a cold night?", id="two", group="two")
    with pytest.raises(ValueError, match="Near-duplicate"):
        audit([a, b], [])
    assert audit([a, b.model_copy(update={"group": a.group})], [])["within_group_near_pairs"] == 1


def test_protected_request_overlap_and_no_turn_padding_bypass():
    work, _ = load_workload(BENCHMARK)
    protected = tuple(case.request for case in work.cases)
    first = protected[0]
    with pytest.raises(ValueError, match="Protected benchmark overlap"):
        audit([example(request=first)], protected)
    with pytest.raises(ValueError, match="Protected benchmark overlap"):
        wrapped = CompletionRequest(messages=[{"role": "assistant", "content": "Different fictional context"},
                                              {"role": "user", "content": first.prompt}])
        audit([example(request=wrapped)], protected)


def test_conversation_translation_and_independent_annotation():
    text = "[translation]\nm[hi,context] M:S>Return text only || U>बैटरी गर्म है || A>One statement. || U>इसे फ़्रेंच में लिखें"
    with patch("socket.socket", side_effect=AssertionError("network")):
        row, = parse_source(text)
    assert row.category == "translation" and row.complexity == "medium"
    assert [m.role.value for m in row.request.messages] == ["system", "user", "assistant", "user"]
    assert row.request.prompt is None and row.language == "hi"
    assert b"\xe0" in dataset_bytes([row])
    assert set(row.request.model_dump()) == set(CompletionRequest.model_fields)


def test_generated_corpus_checksum_and_repeatability():
    inputs = [DIRECTORY / "b09-source.txt", BENCHMARK]
    first, second = build(*inputs), build(*inputs)
    for filename in first:
        assert first[filename] == second[filename] == (DIRECTORY / "b09-v1" / filename).read_bytes()
    corpus, digest = load_dataset(DIRECTORY / "b09-v1/examples.jsonl")
    assert len(corpus) == 354 and len({row.group for row in corpus}) == 352
    assert len({row.category for row in corpus}) == 14
    assert {row.complexity for row in corpus} == {None, "low", "medium", "high"}
    assert {row.language for row in corpus} == {"en", "hi-latn", "hi", "es", "mixed"}
    assert all(x in distribution(corpus)["tags"] for x in ("alternative", "long_simple", "short_difficult", "quoted"))
    assert sum(row.mixed for row in corpus) == 7 and sum(row.ambiguous for row in corpus) == 29
    assert sha256(dataset_bytes(corpus)).hexdigest() == digest


def test_explicit_split_manifest_has_no_group_overlap():
    rows, digest = load_dataset(DIRECTORY / "b09-v1/examples.jsonl")
    manifest = SplitManifest.model_validate_json((DIRECTORY / "b09-v1/splits.json").read_bytes())
    assert manifest == split_dataset(tuple(reversed(rows)), digest)
    splits = partition(rows, manifest, digest)
    groups = [{row.group for row in items} for items in splits.values()]
    assert [len(items) for items in splits.values()] == [214, 70, 70]
    assert len(set.union(*groups)) == sum(map(len, groups))
    assert all(len({row.category for row in items}) == 14 for items in splits.values())
    with pytest.raises(ValueError, match="does not match"):
        partition(rows, manifest, "0" * 64)


def test_legacy_data_is_a_separate_tier_corpus():
    import json
    legacy = json.loads((ROOT / "data/labeled_prompts.json").read_text())
    assert {row["tier"] for row in legacy} == {1, 2, 3}
    assert len(legacy) >= 200 and "category" not in legacy[0]


def test_coverage_flags_detect_concentrated_languages_and_imbalanced_labels():
    a = example("एक प्रश्न", language="hi")
    b = example("এক task", category="translation")
    flags = coverage_flags([a, a, a, b])
    assert flags["concentrated_languages"] == ["hi"]
    assert flags["category_imbalance_at_least_three_to_one"]
    assert "summarization" in flags["missing_categories"]
