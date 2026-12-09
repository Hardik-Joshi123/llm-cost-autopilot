"""Offline coverage of shared response outcomes and actual adapter integration."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from anthropic.types import Message, TextBlock, ThinkingBlock, Usage
from anthropic.types.container import Container
from google.genai import types
from openai.types.chat import ChatCompletion

from llm_cost_router.core.exceptions import ProviderExecutionError
from llm_cost_router.providers import AnthropicAdapter, GeminiAdapter, OllamaAdapter, OpenAIAdapter
from llm_cost_router.providers.interface import ProviderRequest, TokenUsage
from llm_cost_router.providers.normalization import normalize_response

pytestmark = [pytest.mark.unit, pytest.mark.providers]


@pytest.fixture
def completion_request():
    return ProviderRequest(model="requested", prompt="private prompt", request_id="request-23",
                           metadata={"outcome": "caller outcome", "authorization": "caller key"})


def normalized(request, provider, finish, content="answer", **kwargs):
    fields = {
        "provider": provider, "model": "returned", "content": content, "finish_reason": finish,
        "latency_ms": 12.5, "usage": None, "raw_response": None, **kwargs,
    }
    return normalize_response(request=request, **fields)


@pytest.mark.parametrize("provider,finish,expected", [
    ("openai", "stop", "completed"),
    ("openai", "length", "truncated"),
    ("openai", "content_filter", "blocked"),
    ("openai", "tool_calls", "non_text"),
    ("openai", "function_call", "non_text"),
    ("openai", None, "incomplete"),
    ("anthropic", "end_turn", "completed"),
    ("anthropic", "stop_sequence", "completed"),
    ("anthropic", "max_tokens", "truncated"),
    ("anthropic", "model_context_window_exceeded", "truncated"),
    ("anthropic", "tool_use", "non_text"),
    ("anthropic", "pause_turn", "incomplete"),
    ("anthropic", "refusal", "blocked"),
    ("gemini", "STOP", "completed"),
    ("gemini", "MAX_TOKENS", "truncated"),
    *[("gemini", reason, "blocked") for reason in (
        "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
        "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION",
    )],
    *[("gemini", reason, "non_text") for reason in (
        "MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL", "TOO_MANY_TOOL_CALLS",
    )],
    *[("gemini", reason, "incomplete") for reason in (
        "CONTINUATION", "NO_IMAGE", "IMAGE_OTHER", "LANGUAGE", "FINISH_REASON_UNSPECIFIED", "OTHER", None,
    )],
    ("ollama", "stop", "completed"),
    ("ollama", "length", "truncated"),
    ("ollama", None, "completed"),
    ("ollama", "unknown", "incomplete"),
    ("unknown", "stop", "incomplete"),
])
def test_native_finish_mapping(completion_request, provider, finish, expected):
    result = normalized(completion_request, provider, finish, content="  exact\n")
    assert result.metadata == {"outcome": expected}
    assert result.finish_reason == finish
    assert (result.provider, result.model, result.content) == (provider, "returned", "  exact\n")
    assert result.request_id == "request-23" and result.latency_ms == 12.5


@pytest.mark.parametrize("provider,finish,content,signals,outcome", [
    ("openai", "stop", "", {}, "empty"),
    ("openai", "stop", "\t \n", {}, "empty"),
    ("openai", "stop", "", {"has_candidate": False}, "no_candidates"),
    ("openai", "stop", "partial", {"blocked": True, "non_text": True}, "blocked"),
    ("openai", "stop", "partial", {"non_text": True}, "non_text"),
    ("anthropic", "pause_turn", "partial", {"non_text": True}, "incomplete"),
    ("anthropic", "max_tokens", "", {"non_text": True}, "truncated"),
    ("gemini", types.FinishReason.STOP, "partial", {"block_reason": types.BlockedReason.SAFETY}, "blocked"),
    ("gemini", None, "", {"block_reason": "SAFETY", "has_candidate": False}, "blocked"),
    ("gemini", "MAX_TOKENS", "", {}, "truncated"),
    ("gemini", "unknown", "", {}, "incomplete"),
    ("ollama", "length", "partial", {"unfinished": True}, "incomplete"),
    ("ollama", "unexpected", "partial", {"unfinished": True}, "incomplete"),
])
def test_conflicting_signals_preserve_text(completion_request, provider, finish, content, signals, outcome):
    result = normalized(completion_request, provider, finish, content, **signals)
    assert result.metadata["outcome"] == outcome
    assert result.content == content
    if finish == types.FinishReason.STOP:
        assert result.finish_reason == "STOP"
        assert result.metadata["prompt_block_reason"] == "SAFETY"


@pytest.mark.parametrize("usage", [
    None,
    TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0),
    TokenUsage(output_tokens=0, raw_usage={"cache_read_input_tokens": 0}),
    TokenUsage(input_tokens=1, output_tokens=2, total_tokens=9, raw_usage={"details": {"reasoning_tokens": 5}}),
])
def test_usage_identity_and_metadata_isolation(completion_request, usage):
    supplied = {"outcome": "blocked", "prompt_block_reason": "forged", "safe": {"ids": ["id"]}}
    raw = {"authorization": "private token", "reasoning": "private thought", "error": "private upstream body"}
    first = normalized(completion_request, "openai", "stop", model=None, metadata=supplied, raw_response=raw, usage=usage)
    second = normalized(completion_request, "openai", "stop", metadata=supplied, usage=usage)
    assert first.model == "requested" and first.usage is usage and first.raw_response is raw
    assert first.metadata == {"safe": {"ids": ["id"]}, "outcome": "completed"}
    first.metadata["safe"]["ids"].append("new")
    assert second.metadata["safe"]["ids"] == supplied["safe"]["ids"] == ["id"]
    assert supplied["outcome"] == "blocked"
    assert "raw_response" not in first.model_dump()
    assert "private" not in first.model_dump_json() and "caller key" not in first.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize("choices,expected", [
    ([], "no_candidates"),
    ([{"message": {"role": "assistant", "content": "  answer\n"}, "finish_reason": "stop", "index": 0}], "completed"),
    ([{"message": {"role": "assistant", "content": "  answer\n", "refusal": "private refusal"},
       "finish_reason": "stop", "index": 0}], "blocked"),
    ([{"message": {"role": "assistant", "content": "  answer\n",
                  "function_call": {"name": "f", "arguments": "private arguments"}},
       "finish_reason": "stop", "index": 0}], "non_text"),
])
async def test_openai_sdk_normalization(completion_request, choices, expected, caplog):
    raw = ChatCompletion.model_validate({
        "id": "response", "object": "chat.completion", "model": "actual", "created": 1,
        "system_fingerprint": "fp_test", "choices": choices,
        "usage": {"prompt_tokens": 0, "completion_tokens": 1, "total_tokens": 7},
    })
    send = AsyncMock(return_value=raw)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=send)))
    with caplog.at_level("INFO", logger="llm_cost_router"):
        result = await OpenAIAdapter(client=client).complete(completion_request)
    assert result.metadata == {"id": "response", "system_fingerprint": "fp_test", "outcome": expected}
    assert result.content == ("  answer\n" if choices else "")
    assert result.model == "actual" and result.usage.total_tokens == 7
    assert result.usage.input_tokens == 0
    assert "private" not in result.model_dump_json()
    assert "private prompt" not in caplog.text and "answer" not in caplog.text
    send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason,outcome", [("stop_sequence", "completed"), ("refusal", "blocked")])
async def test_anthropic_sdk_normalization(completion_request, reason, outcome):
    raw = Message(
        id="message-id", type="message", role="assistant", model="actual", stop_reason=reason,
        container=Container(id="container-id", expires_at=datetime(2026, 12, 4, tzinfo=timezone.utc)),
        content=[TextBlock(type="text", text=" first\n"),
                 ThinkingBlock(type="thinking", thinking="private thought", signature="private signature"),
                 TextBlock(type="text", text="second ")],
        usage=Usage(input_tokens=0, output_tokens=1, cache_read_input_tokens=3),
    )
    send = AsyncMock(return_value=raw)
    result = await AnthropicAdapter(client=SimpleNamespace(messages=SimpleNamespace(create=send))).complete(completion_request)
    assert result.metadata["outcome"] == outcome and result.finish_reason == reason
    assert result.content == " first\nsecond " and result.model == "actual"
    assert result.metadata["container"] == {"id": "container-id", "expires_at": "2026-12-04T00:00:00+00:00"}
    assert result.usage.raw_usage["cache_read_input_tokens"] == 3
    assert "private" not in result.model_dump_json()
    send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("block,tool,expected", [
    ("SAFETY", True, "blocked"),
    ("BLOCKED_REASON_UNSPECIFIED", True, "non_text"),
    ("BLOCKED_REASON_UNSPECIFIED", False, "completed"),
])
async def test_gemini_sdk_normalization(completion_request, block, tool, expected):
    parts = [types.Part(text=" exact "), types.Part(text="private thought", thought=True)]
    if tool:
        parts.append(types.Part(function_call=types.FunctionCall(name="f", args={"secret": "private argument"})))
    raw = types.GenerateContentResponse(
        model_version="actual",
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=block),
        candidates=[types.Candidate(finish_reason=types.FinishReason.STOP, content=types.Content(parts=parts))],
    )
    send = AsyncMock(return_value=raw)
    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=send)))
    result = await GeminiAdapter(client=client).complete(completion_request)
    assert result.content == " exact " and result.finish_reason == "STOP"
    assert result.metadata["outcome"] == expected
    assert result.metadata.get("prompt_block_reason") == ("SAFETY" if block == "SAFETY" else None)
    assert "private" not in result.model_dump_json()
    send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("done,reason,content,outcome", [
    (True, "stop", " exact ", "completed"),
    (True, "stop", " \t", "non_text"),
    (True, "length", "", "truncated"),
    (False, "length", " exact ", "incomplete"),
])
async def test_ollama_transport_normalization(completion_request, done, reason, content, outcome):
    requests = []

    def respond(req):
        requests.append(req)
        return httpx.Response(200, json={
            "done": done, "done_reason": reason, "model": "actual",
            "message": {"role": "assistant", "content": content, "thinking": "private thought"},
            "eval_count": 0, "total_duration": 20,
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await OllamaAdapter(client=client).complete(completion_request)
    assert result.metadata == {"outcome": outcome, "total_duration": 20}
    assert result.finish_reason == reason and result.content == content and result.model == "actual"
    assert result.usage.output_tokens == 0 and result.usage.total_tokens is None
    assert "private" not in result.model_dump_json()
    assert len(requests) == 1 and requests[0].url.path == "/api/chat"


@pytest.mark.asyncio
async def test_upstream_error_details_are_not_exposed_by_normalization(completion_request):
    async def broken(**kwargs):
        raise RuntimeError("private upstream exception body")

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=broken)))
    with pytest.raises(ProviderExecutionError) as caught:
        await GeminiAdapter(client=client).complete(completion_request)
    assert "private" not in str(caught.value.to_problem_details()) + str(caught.value)
