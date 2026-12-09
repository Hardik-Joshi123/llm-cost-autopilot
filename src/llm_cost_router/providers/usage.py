"""Normalize usage counters without assuming absent counts are zero."""

from collections.abc import Mapping
from typing import Any

from llm_cost_router.core.exceptions import ProviderExecutionError
from llm_cost_router.providers.interface import TokenUsage


_COUNTERS = frozenset("""
    prompt_tokens completion_tokens total_tokens audio_tokens cache_write_tokens cached_tokens image_tokens text_tokens
    accepted_prediction_tokens rejected_prediction_tokens reasoning_tokens input_tokens output_tokens thinking_tokens
    cache_creation_input_tokens cache_read_input_tokens ephemeral_5m_input_tokens ephemeral_1h_input_tokens
    web_fetch_requests web_search_requests token_count cached_content_token_count candidates_token_count
    prompt_token_count thoughts_token_count tool_use_prompt_token_count total_token_count
    prompt_eval_count eval_count prompt_eval_cached_count
""".split())
_DETAILS = frozenset("""
    prompt_tokens_details completion_tokens_details cache_creation output_tokens_details server_tool_use
    cache_tokens_details candidates_tokens_details tool_use_prompt_tokens_details
""".split())
_LABELS = {
    "modality": {"MODALITY_UNSPECIFIED", "TEXT", "IMAGE", "VIDEO", "AUDIO", "DOCUMENT"},
    "traffic_type": {
        "TRAFFIC_TYPE_UNSPECIFIED", "ON_DEMAND", "ON_DEMAND_PRIORITY", "ON_DEMAND_FLEX",
        "ON_DEMAND_OFFPEAK", "PROVISIONED_THROUGHPUT",
    },
    "service_tier": {"standard", "priority", "batch"},
    "openai_service_tier": {"auto", "default", "flex", "scale", "priority", "fast", "unknown", "conflict"},
    "speed": {"standard", "fast"},
    "inference_geo": {"global", "us"},
}


def _count(value: Any) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ProviderExecutionError("Provider returned malformed token usage.")
    return value


def _safe_details(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Keep documented counter fields and structured breakdowns only."""
    result: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _COUNTERS:
            result[key] = _count(value)
        elif key in _DETAILS:
            if value is None:
                result[key] = None
            elif isinstance(value, Mapping):
                result[key] = _safe_details(value)
            elif isinstance(value, list):
                result[key] = [_safe_details(item) for item in value if isinstance(item, Mapping)]
        elif key in _LABELS and (value is None or isinstance(value, str) and value in _LABELS[key]):
            result[key] = value
    return result


def _sum_known(*counts: int | None) -> int | None:
    if any(count is None for count in counts):
        return None
    return sum(count for count in counts if count is not None)


def normalize_usage(
    provider: str,
    *,
    input_tokens: Any,
    output_tokens: Any,
    reported_total: Any = None,
    raw_usage: Mapping[str, Any],
) -> TokenUsage:
    """Accept extracted provider fields and construct canonical usage."""
    input_count = _count(input_tokens)
    output_count = _count(output_tokens)
    total = _count(reported_total)
    raw = _safe_details(raw_usage)
    input_total = input_count
    if provider == "anthropic":
        input_total = _sum_known(input_count, raw.get("cache_creation_input_tokens"), raw.get("cache_read_input_tokens"))
        derived = _sum_known(input_total, output_count)
    elif provider == "gemini":
        # Cached content is already in the prompt count. Thought and tool prompt
        # counts are separate and may be absent independently.
        derived = _sum_known(input_count, output_count, raw.get("thoughts_token_count"),
                             raw.get("tool_use_prompt_token_count"))
    else:
        derived = _sum_known(input_count, output_count)
    return TokenUsage(
        input_tokens=input_count,
        output_tokens=output_count,
        input_tokens_total=input_total,
        total_tokens=total if total is not None else derived,
        total_source="reported" if total is not None else ("derived" if derived is not None else "unknown"),
        raw_usage=raw,
    )
