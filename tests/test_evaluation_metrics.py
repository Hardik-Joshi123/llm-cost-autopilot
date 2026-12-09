from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import pytest

from llm_cost_router.evaluation.contracts import EvaluationInput, MetricSpec, ObservedModel
from llm_cost_router.evaluation.registry import LOCAL_EVALUATOR, METRICS
from llm_cost_router.evaluation.reporting import aggregate, classification_report
from test_evaluation_contracts import case
from test_evaluation_dataset import read_corpus


def evaluate(metric, answer, reference=None, *, normalization=None, outcome="completed", **fields):
    record = case(names=(metric,), reference=reference)
    if normalization is not None:
        spec = MetricSpec(id=metric, normalization=normalization)
        record = record.model_copy(update={"rubric": record.rubric.model_copy(update={"metrics": (spec,)})})
    item = EvaluationInput(id="controlled-fixture", case=record, answer=answer, outcome=outcome,
                           provenance="synthetic_fixture", mode="unary", **fields)
    return LOCAL_EVALUATOR.evaluate(item)


@pytest.mark.parametrize(("answer", "options", "passed"), [
    ("  cafe\u0301\n", {"case_fold": True}, True), ("café", {}, False),
    ("Café.", {}, False), ("prefix Café suffix", {}, False),
    (" Alternative  answer ", {"whitespace": "collapse"}, True),
])
def test_exact_normalization_and_alternatives(answer, options, passed):
    result = evaluate("exact", answer, {"type": "text", "accepted": ["Café", "Alternative answer"]}, normalization=options)
    assert result.metrics[0].passed is passed


@pytest.mark.parametrize(("expected", "answer", "options", "status", "passed"), [
    ("0.5", "1/2", {}, "evaluated", True),
    ("-12", "12", {}, "evaluated", False),
    ("0.003", "3e-3 V", {"unit": "V"}, "evaluated", True),
    ("3", "3 m", {"unit": "cm"}, "evaluated", False),
    ("3", "3 M", {"unit": "m"}, "evaluated", False),
    ("3", "3.001", {"absolute": "0.001"}, "evaluated", True),
    ("3", "3.002", {"absolute": "0.001"}, "evaluated", False),
    ("0", "0.001", {"relative": "0.1"}, "evaluated", False),
    ("10", "11", {"relative": "0.1"}, "evaluated", True),
    ("10", "10 or 11", {}, "invalid_input", None),
    ("10", "10 11", {}, "invalid_input", None),
    ("10", "NaN", {}, "invalid_input", None),
    ("10", "Infinity", {}, "invalid_input", None),
    ("10", "1/0", {}, "invalid_input", None),
    ("10", "1e900", {}, "limited", None),
    ("1/0", "10", {}, "invalid_reference", None),
])
def test_numeric_exact_arithmetic_and_errors(expected, answer, options, status, passed):
    result = evaluate("numeric", answer, {"type": "number", "expected": expected, **options})
    assert (result.metrics[0].status, result.metrics[0].passed) == (status, passed)


@pytest.mark.parametrize(("answer", "expected", "semantics", "parts", "passed"), [
    ('["A","B","D"]', ["A", "B", "C"], "set", ("0.6666666666666666666666666666666666666667",) * 3, False),
    ('["A","A","B"]', ["A", "B"], "set", ("1", "1", "1"), True),
    ('["A","A","B"]', ["A", "B"], "multiset", ("0.6666666666666666666666666666666666666667", "1", "0.8"), False),
    ('["B","A"]', ["A", "B"], "ordered", ("0.5", "0.5", "0.5"), False),
    ("[]", ["A"], "set", (None, "0", "0"), False),
    ('["A"]', [], "set", ("0", None, "0"), False),
    ("[]", [], "set", (None, None, None), True),
])
def test_item_matching_counts_duplicates_order_and_empty_ratios(answer, expected, semantics, parts, passed):
    item = evaluate("extraction", answer, {"type": "items", "expected": expected, "semantics": semantics}).metrics[0]
    values = dict(item.measures)
    assert tuple(values[key] for key in ("precision", "recall", "f1")) == tuple(
        Decimal(part) if part is not None else None for part in parts
    )
    assert item.passed is passed


def test_lexical_similarity_high_on_wrong_answer_and_lcs_limit():
    reference = {"type": "text", "accepted": ["Wind output increased from 10 to 20 units."]}
    wrong = "Wind output decreased from 20 to 10 units."
    token_f1 = evaluate("token_f1", wrong, reference).metrics[0]
    rouge = evaluate("rouge_l", wrong, reference).metrics[0]
    assert token_f1.score == Decimal("0.875") and rouge.score < token_f1.score
    assert token_f1.passed is None and "lexical_similarity_only" in token_f1.limitations
    assert evaluate("exact", wrong, reference).metrics[0].passed is False
    large = "a " * 501
    bounded = evaluate("rouge_l", large, {"type": "text", "accepted": [large]}).metrics[0]
    assert bounded.status == "limited" and bounded.score is None


@pytest.mark.parametrize(("answer", "passes", "status"), [
    ('{"a":2}', True, "evaluated"), ('{"a":NaN}', False, "evaluated"),
    ('{"a":2,"a":3}', False, "evaluated"), ('{"a":}', False, "evaluated"),
    (chr(96) * 3 + 'json\n{"a":2}\n' + chr(96) * 3, False, "evaluated"),
    ("[" * 17 + "0" + "]" * 17, None, "limited"),
    ('["escaped \\" braces {} []"]', True, "evaluated"),
])
def test_json_raw_parsing_and_limits(answer, passes, status):
    item = evaluate("json_syntax", answer).metrics[0]
    assert (item.status, item.passed) == (status, passes)


def test_structure_content_null_and_optional_fields_remain_distinct():
    ref = {"type": "json", "expected": '{"name":"Pine","amount":11,"note":null}', "fields": [
        {"key": "name", "type": "string"}, {"key": "amount", "type": "number"},
        {"key": "note", "type": "null", "required": False},
    ]}
    candidate = '{"name":"Pine","amount":11}'
    assert evaluate("json_structure", candidate, ref).metrics[0].passed
    assert not evaluate("json_content", candidate, ref).metrics[0].passed
    assert not evaluate("json_structure", '{"name":"Pine","amount":true}', ref).metrics[0].passed
    assert not evaluate("json_structure", '{"name":"Pine","amount":11,"extra":0}', ref).metrics[0].passed
    assert evaluate("json_content", '{"note":null,"amount":11.0,"name":"Pine"}', ref).metrics[0].passed


def test_static_check_never_executes_and_reports_functional_limits(tmp_path):
    sentinel = tmp_path / "must-not-exist.txt"
    code = f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('unsafe')\ndef target(value):\n    return value"
    ref = {"type": "python", "function": "target", "parameters": ["value"]}
    assert evaluate("python_static", code, ref).metrics[0].passed
    assert not sentinel.exists()
    assert not evaluate("python_static", "def target(value)\n    pass", ref).metrics[0].passed
    assert not evaluate("python_static", "def target(*, value):\n    return value", ref).metrics[0].passed
    assert evaluate("functional", code, ref).metrics[0].status == "unsupported"
    assert evaluate("python_static", "x = 0\n" * 600, ref).metrics[0].status == "limited"


def test_missing_incompatible_and_truncated_are_distinct():
    assert evaluate("numeric", "10").metrics[0].status == "unavailable"
    assert evaluate("numeric", "10", {"type": "text", "accepted": ["10"]}).metrics[0].status == "invalid_reference"
    assert evaluate("exact", "x" * 20001, {"type": "text", "accepted": ["x"]}).metrics[0].status == "limited"
    truncated = evaluate("token_f1", "part", {"type": "text", "accepted": ["part answer"]}, outcome="truncated")
    assert truncated.status == "partial" and truncated.metrics[0].status == "evaluated"


def test_local_evaluation_is_model_independent_and_concurrent():
    source = read_corpus()
    record = next(row for row in source.cases if row.id == "qa-tide-marker")

    def assess(name):
        return LOCAL_EVALUATOR.evaluate(EvaluationInput(
            id=f"evaluation-{name}", case=record, answer="wrong", outcome="completed", provenance="synthetic_fixture",
            mode="unary", actual_model=ObservedModel(provider="synthetic", native_model=name),
        ))

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = tuple(pool.map(assess, ("cheap-model", "judge-model")))
    assert a.actual_model != b.actual_model
    assert a.metrics[0].score == b.metrics[0].score == 0
    assert "wrong" not in a.model_dump_json()
    with pytest.raises(TypeError):
        METRICS["numeric"] = METRICS["exact"]


def test_aggregate_bins_and_classification_report_preserve_coverage():
    a = evaluate("exact", "pass", {"type": "text", "accepted": ["pass"]})
    b = evaluate("exact", "irrelevant")
    c = evaluate("exact", "wrong", {"type": "text", "accepted": ["pass"]}, normalization={"case_fold": True})
    report = aggregate([a, b, c])
    assert report["coverage"]["fully_evaluated"] == 2 and report["coverage"]["unavailable"] == 1
    assert report["metrics"][0]["statuses"] == {"evaluated": 2, "unavailable": 1}
    assert [group["scored"] for group in report["metrics"][0]["distributions"]] == [1, 1]
    classified = classification_report([("a", "a"), ("b", "a"), ("b", "b"), ("a", None)], labels=("a", "b", "c"))
    assert classified["accuracy"] == Decimal("0.5")
    assert classified["classes"]["a"]["precision"] == Decimal("0.5")
    assert classified["classes"]["b"]["recall"] == Decimal("0.5")
    assert classified["classes"]["c"]["precision"] is None
