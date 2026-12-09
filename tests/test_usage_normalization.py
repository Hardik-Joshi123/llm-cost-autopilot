import pytest

from llm_cost_router.core.exceptions import ProviderExecutionError
from llm_cost_router.providers.usage import normalize_usage

pytestmark = [pytest.mark.unit, pytest.mark.providers]


@pytest.mark.parametrize("provider,counts,raw,input_total,total,source", [
    ("openai", (10, 5, 20), {"completion_tokens_details": {"reasoning_tokens": 3}}, 10, 20, "reported"),
    ("openai", (10, 5, None), {"prompt_tokens_details": {"cached_tokens": 7}}, 10, 15, "derived"),
    ("anthropic", (10, 5, None), {"cache_creation_input_tokens": 4, "cache_read_input_tokens": 3,
                                 "cache_creation": {"ephemeral_5m_input_tokens": 4}}, 17, 22, "derived"),
    ("anthropic", (10, 5, None), {"cache_creation_input_tokens": 4}, None, None, "unknown"),
    ("gemini", (10, 5, 39), {"cached_content_token_count": 7, "thoughts_token_count": 4}, 10, 39, "reported"),
    ("gemini", (10, 5, None), {"cached_content_token_count": 7, "thoughts_token_count": 4,
                             "tool_use_prompt_token_count": 2}, 10, 21, "derived"),
    ("gemini", (10, 5, None), {}, 10, None, "unknown"),
    ("ollama", (None, 0, None), {}, None, None, "unknown"),
    ("ollama", (0, 0, None), {}, 0, 0, "derived"),
    ("ollama", (None, None, None), {}, None, None, "unknown"),
])
def test_usage_semantics(provider, counts, raw, input_total, total, source):
    usage = normalize_usage(provider, input_tokens=counts[0], output_tokens=counts[1],
                            reported_total=counts[2], raw_usage=raw)
    assert (usage.input_tokens, usage.output_tokens) == counts[:2]
    assert (usage.input_tokens_total, usage.total_tokens, usage.total_source) == (input_total, total, source)
    assert usage.effective_total_tokens == total
    assert usage.raw_usage == raw


@pytest.mark.parametrize("value", [True, False, -1, "5", 2.0, {}])
def test_invalid_primary_and_nested_counters(value):
    with pytest.raises(ProviderExecutionError, match="malformed token usage"):
        normalize_usage("openai", input_tokens=value, output_tokens=0, raw_usage={})
    with pytest.raises(ProviderExecutionError, match="malformed token usage"):
        normalize_usage("openai", input_tokens=0, output_tokens=0,
                        raw_usage={"completion_tokens_details": {"reasoning_tokens": value}})


def test_usage_serialization_retains_only_safe_breakdown():
    raw = {"prompt_tokens_details": {"cached_tokens": 0, "authorization": "private header"},
           "private_prompt": "private content"}
    usage = normalize_usage("openai", input_tokens=0, output_tokens=None, raw_usage=raw)
    assert usage.raw_usage == {"prompt_tokens_details": {"cached_tokens": 0}}
    assert "private" not in usage.model_dump_json()
    usage.raw_usage["prompt_tokens_details"]["cached_tokens"] = 1
    assert raw["prompt_tokens_details"]["cached_tokens"] == 0


def test_gemini_retains_installed_sdk_modality_and_traffic_labels():
    raw = {"traffic_type": "ON_DEMAND_FLEX", "prompt_tokens_details": [{"modality": "TEXT", "token_count": 0}]}
    usage = normalize_usage("gemini", input_tokens=0, output_tokens=0, reported_total=0, raw_usage=raw)
    assert usage.raw_usage == raw
