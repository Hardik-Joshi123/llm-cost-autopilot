import pytest
from pydantic import ValidationError

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.categorization import categorize
from llm_cost_router.classifier.complexity import DEFAULT_POLICY, ComplexityPolicy, analyze_complexity
from llm_cost_router.classifier.request_features import extract_features


def score(prompt, *, policy=DEFAULT_POLICY, **settings):
    f = extract_features(CompletionRequest(prompt=prompt, **settings))
    return analyze_complexity(f, categorize(f), policy)


@pytest.mark.parametrize(("prompt", "level", "points", "reason"), [
    ("What is the capital of France?", "low", 0, None),
    ("¿Qué?", "unknown", None, None),
    ("Calculate 7 + 5.", "low", 2, "mathematical_operation"),
    ("Write a Python function that adds two numbers.", "low", 8, "technical_operation"),
    ("Prove the result using induction.", "high", 38, "explicit_proof"),
    ("Design a distributed system that preserves consistency under faults.", "high", 34, "technical_depth"),
    ("Debug concurrent code and explain the trade-offs in detail.", "high", 42, "interacting_constraints"),
    ("Compare TCP and UDP step by step.", "medium", 22, "multi_step_reasoning"),
    ("Summarize this document and extract invoice numbers, then translate the summary.", "low", 10, "multiple_deliverables"),
    ("Translate this into French and return JSON.", "low", 4, "structured_output"),
])
def test_explainable_categories_and_levels(prompt, level, points, reason):
    result = score(prompt)
    assert (result.level, result.score) == (level, points)
    assert result.raw_score == sum(result.components.model_dump().values())
    if reason:
        assert reason in {item.reason for item in result.contributions}
    else:
        assert not result.contributions


def test_long_simple_transformation_and_repeated_directives():
    long = score("Summarize this document: " + "design constraints and architecture. " * 2000)
    assert long.level == "medium" and long.components.input == 12
    assert long.components.reasoning == long.components.technical == 0
    repeat = score("Analyze this. " * 500)
    assert repeat.level == "medium" and repeat.components.reasoning == 10
    assert repeat.components.output == 0 and "incomplete_features" in repeat.uncertainty
    assert score("Calculate 2 + 3", max_tokens=100000).score == score("Calculate 2 + 3").score


def test_contextual_and_ambiguous_results_keep_separate_dimensions():
    request = CompletionRequest(messages=[
        {"role": "assistant", "content": "```python\ndef f(x): return x\n```"},
        {"role": "user", "content": "Fix the above"},
    ])
    f = extract_features(request)
    result = analyze_complexity(f, categorize(f))
    assert result.score == 13 and result.components.context == 5
    absent = score("Fix the above")
    assert absent.score is None and absent.level == "unknown"
    assert absent.uncertainty == ("missing_context", "ambiguous_task")
    choice = score("Summarize or translate this.")
    assert choice.score == 0 and choice.uncertainty == ("ambiguous_task",)


@pytest.mark.parametrize("values", [
    {"medium_at": 0}, {"high_at": 101}, {"medium_at": 12, "high_at": 12}, {"medium_at": 34, "high_at": 12},
    {"medium_at": True}, {"high_at": float("inf")}, {"version": "other"},
])
def test_invalid_policy(values):
    with pytest.raises(ValidationError):
        ComplexityPolicy.model_validate(values)


def test_threshold_boundaries_clamping_and_immutable_defaults():
    assert score("Calculate 1 + 1", policy=ComplexityPolicy(medium_at=2, high_at=3)).level == "medium"
    assert score("Calculate 1 + 1", policy=ComplexityPolicy(medium_at=1, high_at=2)).level == "high"
    assert score("Calculate 1 + 1").level == "low"
    with pytest.raises(ValidationError):
        DEFAULT_POLICY.high_at = 2
    f = extract_features(CompletionRequest(messages=[
        {"role": "assistant", "content": "Earlier history"},
        {"role": "user", "content": "Prove this in detail step by step with constraints and architecture. "
         "Design a distributed system. Extract it from the above and return JSON.\n\n" + "context. " * 8000},
    ]))
    analyzed = analyze_complexity(f, categorize(f))
    assert analyzed.raw_score == 108 and analyzed.score == 100
    assert analyzed.model_dump_json() == analyze_complexity(f, categorize(f)).model_dump_json()
    assert "Earlier history" not in analyzed.model_dump_json()
