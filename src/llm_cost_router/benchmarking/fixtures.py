"""Deterministic SDK response fixtures. No SDK client or network transport is created."""

import asyncio
from collections.abc import AsyncGenerator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import anthropic
from anthropic.types import Message, RawMessageStreamEvent
from google import genai
from google.genai import types
import httpx
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic import TypeAdapter

from llm_cost_router.benchmarking.metrics import Case, Scenario
from llm_cost_router.providers import AnthropicAdapter, GeminiAdapter, OpenAIAdapter
from llm_cost_router.providers.interface import BaseProvider


@dataclass
class Probe:
    case: Case
    calls: int = 0
    accounting_id: UUID | None = None


invocation: ContextVar[Probe] = ContextVar("offline_benchmark_invocation")
_EVENTS = TypeAdapter(RawMessageStreamEvent)


@dataclass(frozen=True)
class Output:
    answer: str
    receipt: str
    scenario: Scenario
    input_tokens: int
    output_tokens: int


@dataclass
class Stream:
    events: Sequence[Any]

    async def __aiter__(self) -> AsyncGenerator[Any, None]:
        for event in self.events:
            await asyncio.sleep(0)
            yield event

    async def close(self) -> None:
        pass


async def _output(provider: str) -> Output:
    probe = invocation.get()
    probe.calls += 1
    ordinal = probe.calls
    if ordinal > 3:
        raise RuntimeError("Unexpected synthetic generation.")
    case = probe.case
    scenario = case.scenario if ordinal == 1 else "success"
    await asyncio.sleep(0.001)
    if scenario == "timeout":
        request = httpx.Request("POST", "https://offline.invalid/generation")
        if provider == "openai":
            raise APITimeoutError(request)
        if provider == "anthropic":
            raise anthropic.APITimeoutError(request)
        raise TimeoutError("Synthetic timeout.")
    if scenario == "provider_error":
        request = httpx.Request("POST", "https://offline.invalid/generation")
        if provider == "openai":
            raise APIConnectionError(request=request)
        if provider == "anthropic":
            raise anthropic.APIConnectionError(request=request)
        raise httpx.ConnectError("Synthetic connection error.", request=request)
    text = case.request.prompt or "".join(message.content for message in case.request.messages or [])
    answer = case.answer if ordinal == 1 else "Synthetic reference." if ordinal == 2 else "5"
    count = 16 + (len(text.encode("utf-8", errors="surrogatepass")) + 3) // 4 + 11 * (ordinal - 1)
    return Output(answer, f"offline-{case.id}-{ordinal}", scenario, 0 if scenario == "zero" else count,
                  0 if scenario == "zero" else max(1, len(answer) // 4))


async def _openai(*, model: str, stream: bool = False, **_kwargs) -> ChatCompletion | Stream:
    fixture = await _output("openai")
    usage = None
    if fixture.scenario != "unknown":
        usage = {
            "prompt_tokens": fixture.input_tokens, "completion_tokens": fixture.output_tokens,
            "total_tokens": fixture.input_tokens + fixture.output_tokens,
            "prompt_tokens_details": {} if fixture.scenario == "partial" else {"cached_tokens": 0},
        }
    common = {"id": fixture.receipt, "created": 1, "model": model, "service_tier": "default"}
    if stream:
        return Stream([
            ChatCompletionChunk.model_validate({
                **common, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {"content": fixture.answer},
                     "finish_reason": None if fixture.scenario == "incomplete_stream" else "stop"},
                ],
            }),
            ChatCompletionChunk.model_validate({**common, "object": "chat.completion.chunk", "choices": [], "usage": usage}),
        ])
    return ChatCompletion.model_validate({
        **common, "object": "chat.completion", "usage": usage, "choices": [
            {"index": 0, "message": {"role": "assistant", "content": fixture.answer}, "finish_reason": "stop"},
        ],
    })


async def _anthropic(*, model: str, stream: bool = False, **_kwargs) -> Message | Stream:
    fixture = await _output("anthropic")
    usage = {"input_tokens": fixture.input_tokens, "output_tokens": fixture.output_tokens}
    if fixture.scenario != "partial":
        usage.update(cache_read_input_tokens=0, cache_creation_input_tokens=0)
    message = Message.model_validate({
        "id": fixture.receipt, "model": model, "role": "assistant", "type": "message",
        "content": [{"type": "text", "text": fixture.answer}], "stop_reason": "end_turn", "usage": usage,
    })
    if fixture.scenario == "unknown":
        message = message.model_copy(update={"usage": None})
    if not stream:
        return message
    start = _EVENTS.validate_python({"type": "message_start", "message": {
        "id": fixture.receipt, "model": model, "role": "assistant", "type": "message", "content": [],
        "usage": {"input_tokens": fixture.input_tokens, "output_tokens": 0},
    }})
    start = start.model_copy(update={"message": message.model_copy(update={"content": []})})
    delta = _EVENTS.validate_python({
        "type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": fixture.output_tokens},
    })
    if fixture.scenario == "unknown":
        delta = delta.model_copy(update={"usage": None})
    events = [
        start, _EVENTS.validate_python({"type": "content_block_start", "index": 0,
                                       "content_block": {"type": "text", "text": fixture.answer}}),
        _EVENTS.validate_python({"type": "content_block_stop", "index": 0}),
        delta, _EVENTS.validate_python({"type": "message_stop"}),
    ]
    return Stream(events[:3] if fixture.scenario == "incomplete_stream" else events)


async def _gemini(*, model: str, **_kwargs) -> types.GenerateContentResponse:
    fixture = await _output("gemini")
    return types.GenerateContentResponse.model_validate({
        "model_version": model, "response_id": fixture.receipt, "candidates": [
            {"index": 0, "content": {"parts": [{"text": fixture.answer}]}, "finish_reason": "STOP"},
        ],
        "usage_metadata": None if fixture.scenario == "unknown" else {
            "prompt_token_count": fixture.input_tokens, "candidates_token_count": fixture.output_tokens,
            "cached_content_token_count": None if fixture.scenario == "partial" else 0,
            "thoughts_token_count": 0, "tool_use_prompt_token_count": 0,
        },
    })


async def _gemini_stream(**kwargs) -> AsyncGenerator[types.GenerateContentResponse, None]:
    response = await _gemini(**kwargs)

    async def iterate():
        yield response

    return iterate()


def offline_adapters(timeout: float) -> dict[str, BaseProvider]:
    return {
        "openai": OpenAIAdapter(default_timeout=timeout, client=cast(
            AsyncOpenAI, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_openai))),
        )),
        "anthropic": AnthropicAdapter(default_timeout=timeout, client=cast(
            anthropic.AsyncAnthropic, SimpleNamespace(messages=SimpleNamespace(create=_anthropic)),
        )),
        "gemini": GeminiAdapter(default_timeout=timeout, client=cast(
            genai.Client, SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=_gemini, generate_content_stream=_gemini_stream,
            ))),
        )),
    }
