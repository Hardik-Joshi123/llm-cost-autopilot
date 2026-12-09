"""Shared completion outcomes for the asynchronous provider adapters."""

from collections.abc import Mapping
from copy import deepcopy
from enum import Enum
from typing import Any

from llm_cost_router.providers.interface import Outcome as Outcome, ProviderRequest, ProviderResponse, TokenUsage

_FINISH_OUTCOMES: dict[str, dict[str | None, Outcome]] = {
    "openai": {
        "stop": "completed",
        "length": "truncated",
        "content_filter": "blocked",
        "tool_calls": "non_text",
        "function_call": "non_text",
    },
    "anthropic": {
        "end_turn": "completed",
        "stop_sequence": "completed",
        "max_tokens": "truncated",
        "model_context_window_exceeded": "truncated",
        "tool_use": "non_text",
        "pause_turn": "incomplete",
        "refusal": "blocked",
    },
    "gemini": {
        "STOP": "completed",
        "MAX_TOKENS": "truncated",
        "SAFETY": "blocked",
        "RECITATION": "blocked",
        "BLOCKLIST": "blocked",
        "PROHIBITED_CONTENT": "blocked",
        "SPII": "blocked",
        "IMAGE_SAFETY": "blocked",
        "IMAGE_PROHIBITED_CONTENT": "blocked",
        "IMAGE_RECITATION": "blocked",
        "LANGUAGE": "incomplete",
        "MALFORMED_FUNCTION_CALL": "non_text",
        "UNEXPECTED_TOOL_CALL": "non_text",
        "TOO_MANY_TOOL_CALLS": "non_text",
        "NO_IMAGE": "incomplete",
        "IMAGE_OTHER": "incomplete",
        "CONTINUATION": "incomplete",
    },
    # Ollama's required done flag establishes completion if the reason is absent.
    "ollama": {"stop": "completed", "length": "truncated", None: "completed"},
}


def classify_outcome(
    *,
    provider: str,
    has_text: bool,
    finish_reason: str | Enum | None = None,
    block_reason: str | Enum | None = None,
    blocked: bool = False,
    has_candidate: bool = True,
    unfinished: bool = False,
    non_text: bool = False,
) -> tuple[Outcome, str | None, str | None]:
    """Return the canonical outcome and normalized native reason strings."""
    if isinstance(finish_reason, Enum):
        finish_reason = finish_reason.value
    if isinstance(block_reason, Enum):
        block_reason = block_reason.value
    finish = finish_reason if isinstance(finish_reason, str) else None
    block = block_reason if isinstance(block_reason, str) else None
    termination = _FINISH_OUTCOMES.get(provider, {}).get(finish)
    if blocked or block or termination == "blocked":
        outcome: Outcome = "blocked"
    elif not has_candidate:
        outcome = "no_candidates"
    elif unfinished or termination == "incomplete":
        outcome = "incomplete"
    elif termination == "truncated":
        outcome = "truncated"
    elif non_text or termination == "non_text":
        outcome = "non_text"
    elif termination != "completed":
        outcome = "incomplete"
    elif not has_text:
        outcome = "empty"
    else:
        outcome = "completed"

    # Retain Gemini's existing fallback reasons when there is no native finish.
    if finish is None and provider == "gemini":
        finish = block or ("NO_CANDIDATES" if not has_candidate else None)
    return outcome, finish, block


def normalize_response(
    *,
    provider: str,
    request: ProviderRequest,
    model: str | None,
    content: str,
    finish_reason: str | Enum | None,
    latency_ms: float,
    usage: TokenUsage | None,
    raw_response: Any,
    metadata: Mapping[str, Any] | None = None,
    block_reason: str | Enum | None = None,
    blocked: bool = False,
    has_candidate: bool = True,
    unfinished: bool = False,
    non_text: bool = False,
) -> ProviderResponse:
    outcome, finish, block = classify_outcome(
        provider=provider, has_text=bool(content.strip()), finish_reason=finish_reason, block_reason=block_reason,
        blocked=blocked, has_candidate=has_candidate, unfinished=unfinished, non_text=non_text,
    )
    result_metadata = deepcopy(dict(metadata or {}))
    result_metadata["outcome"] = outcome
    result_metadata.pop("prompt_block_reason", None)
    if block:
        result_metadata["prompt_block_reason"] = block
    reported_model = model if isinstance(model, str) and model.strip() else None
    return ProviderResponse(
        provider=provider,
        model=reported_model or request.model,
        reported_model=reported_model,
        content=content,
        finish_reason=finish,
        usage=usage,
        latency_ms=latency_ms,
        request_id=request.request_id,
        trace_id=request.trace_id,
        metadata=result_metadata,
        raw_response=raw_response,
    )
