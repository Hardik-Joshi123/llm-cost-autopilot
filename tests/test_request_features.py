from unittest.mock import patch

import pytest
from pydantic import ValidationError

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.features import FEATURE_NAMES, feature_vector
from llm_cost_router.classifier.request_features import INTENT_LIMIT, RequestFeatures, extract_features
from llm_cost_router.cost.estimation import _estimate_input
from llm_cost_router.models.capabilities import ProviderCapability as Cap
from llm_cost_router.providers.input_estimation import utf8_size
from llm_cost_router.providers.interface import ProviderRequest


def test_minimal_unicode_and_streaming_options():
    request = CompletionRequest(prompt="¿Qué? 三\n🙂", max_tokens=12, temperature=0, stop_sequences=["stop"], stream=True)
    result = extract_features(request)
    assert (result.characters, result.utf8_bytes, result.words, result.lines) == (9, 16, 3, 2)
    assert result.current_characters == result.characters
    assert result.user_messages == result.message_count == 1 and result.system_messages == result.assistant_messages == 0
    assert result.output_limit == 12 and result.streaming
    assert result.required_capabilities == (Cap.COMPLETION, Cap.MAX_TOKENS, Cap.STOP_SEQUENCES, Cap.STREAMING, Cap.TEMPERATURE)
    assert result.estimated_input_tokens == 14
    assert not result.limitations
    assert RequestFeatures.model_validate_json(result.model_dump_json()) == result


def test_separate_system_and_message_roles_use_the_same_b05_formula():
    request = CompletionRequest(messages=[
        {"role": "system", "content": "Return JSON."},
        {"role": "user", "content": "Prior question", "name": "李"},
        {"role": "assistant", "content": "Prior answer"},
        {"role": "user", "content": "Translate the above into German."},
    ], system_instruction="Use a table.")
    result = extract_features(request)
    assert result.message_count == 4 and result.separate_system_instruction
    assert (result.user_messages, result.assistant_messages, result.system_messages) == (2, 1, 1)
    assert result.characters == sum(len(m.content) for m in request.messages) + len(request.system_instruction)
    assert result.estimated_input_tokens == _estimate_input(ProviderRequest(
        model="offline", messages=request.messages, system_instruction=request.system_instruction,
    ))
    assert result.signals == ("translate",) and result.has_prior_context and result.context_reference
    assert result.output_formats == ("json", "table")
    assert result.required_capabilities == (Cap.CHAT, Cap.SYSTEM_INSTRUCTION)


def test_financial_prompt_estimate_and_existing_unicode_validation():
    with pytest.raises(ValidationError):
        CompletionRequest(prompt="x\ud800")
    assert utf8_size("x\ud800") == 4  # Retain the existing estimator's encoding policy.
    request = CompletionRequest(prompt="x三", system_instruction="🙂")
    result = extract_features(request)
    assert result.utf8_bytes == 8
    assert result.estimated_input_tokens == _estimate_input(ProviderRequest(model="offline", **request.model_dump(exclude={"stream"})))


def test_history_and_missing_current_turn():
    data = [
        {"role": "user", "content": "Write a script"},
        {"role": "assistant", "content": "```python\ndef f(x): return x\n```"},
    ]
    no_current = extract_features(CompletionRequest(messages=data))
    assert no_current.current_characters is None and no_current.limitations == ("missing_current_user",)
    assert no_current.signals == () and no_current.code_fences == 2
    thanks = extract_features(CompletionRequest(messages=[*data, {"role": "user", "content": "Thank you"}]))
    assert thanks.signals == () and not thanks.prior_code
    followup = extract_features(CompletionRequest(messages=[*data, {"role": "user", "content": "Fix the above."}]))
    assert followup.prior_code and followup.signals == ("fix_reference",)


def test_bounded_processing_and_full_counts():
    data = "Summarize this document: " + ("Design a distributed system. 三\n" * 2800)
    result = extract_features(CompletionRequest(prompt=data))
    assert result.characters == len(data) and result.utf8_bytes == len(data.encode())
    assert result.lines == 2801 and result.signals == ("summarize",) and not result.technical_depth
    assert not result.limitations
    limited = extract_features(CompletionRequest(prompt="Analyze " * 600 + " translate this."))
    assert limited.signals == ("reason",)
    assert limited.current_characters > INTENT_LIMIT and limited.limitations == ("intent_window",)
    name = extract_features(CompletionRequest(messages=[{"role": "user", "content": "What now?", "name": "x" * 4097}]))
    assert name.estimated_input_tokens is None and "name_budget" in name.limitations


def test_safe_deterministic_and_local():
    request = CompletionRequest(prompt='Summarize this document: private-X-123. "design" 2 + 2',
                                system_instruction="Return JSON.")
    with patch("socket.socket", side_effect=AssertionError("network")):
        result = extract_features(request)
        assert result.model_dump_json() == extract_features(request).model_dump_json()
    assert "private-X-123" not in result.model_dump_json()
    assert result.signals == ("summarize",) and result.output_formats == ("json",)
    assert result.output_limit is None and result.assistant_messages == 0
    assert len(feature_vector("What is 2 + 2?")) == len(FEATURE_NAMES) == 6


@pytest.mark.parametrize(("field", "value"), [("words", -1), ("lines", float("inf")), ("characters", True),
                                               ("output_limit", 0), ("directive_count", 4), ("schema_version", "future")])
def test_count_and_identity_validation(field, value):
    data = extract_features(CompletionRequest(prompt="Hi")).model_dump()
    with pytest.raises(ValidationError):
        RequestFeatures.model_validate({**data, field: value})
