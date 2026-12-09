"""Typed SDK events and Ollama wire fixtures for the four native streams."""

import asyncio
import json
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from anthropic.types import RawMessageStreamEvent
from google.genai import types
from openai.types.chat import ChatCompletionChunk
from pydantic import TypeAdapter

from llm_cost_router.core.exceptions import (
    ProviderError, ProviderExecutionError, ProviderRequestError, ProviderTimeoutError, ProviderUnavailableError,
)
from llm_cost_router.providers import AnthropicAdapter, GeminiAdapter, OllamaAdapter, OpenAIAdapter
from llm_cost_router.providers.interface import ProviderRequest

pytestmark = [pytest.mark.unit, pytest.mark.providers]
REQUEST = ProviderRequest(model="local:latest", prompt="hello", request_id="rid", trace_id="tid")
ADAPTERS = {"openai": OpenAIAdapter, "anthropic": AnthropicAdapter, "gemini": GeminiAdapter, "ollama": OllamaAdapter}


class EventSource:
    def __init__(self, events, *, error=None, stall=False):
        self.events = events
        self.error = error
        self.closed = False
        self.stall = stall

    def __aiter__(self):
        return self.events_iter()

    async def events_iter(self):
        for event in self.events:
            yield event
        if self.error:
            raise self.error
        if self.stall:
            await asyncio.Event().wait()

    async def close(self):
        self.closed = True

    async def generator(self):
        try:
            async for event in self.events_iter():
                yield event
        finally:
            await self.close()


class Wire(httpx.AsyncByteStream):
    def __init__(self, records, *, error=None, stall=False):
        self.source = EventSource(records, error=error, stall=stall)

    def __aiter__(self):
        return self.source.events_iter()

    async def aclose(self):
        await self.source.close()


def _openai_choice(delta, *, index=0, finish=None):
    return {"index": index, "finish_reason": finish, "delta": delta}


def _openai_chunk(*choices, usage=None):
    return ChatCompletionChunk.model_validate({
        "id": "native", "object": "chat.completion.chunk", "created": 1,
        "model": "actual", "choices": list(choices), "usage": usage,
    })


def _anthropic_events():
    return [
        {"type": "message_start", "message": {
            "id": "native", "type": "message", "role": "assistant", "model": "actual", "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 2,
                      "cache_read_input_tokens": 2, "cache_creation_input_tokens": 3},
        }},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": " α\n"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": ""}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1,
         "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
        {"type": "content_block_delta", "index": 1,
         "delta": {"type": "thinking_delta", "thinking": "private reasoning"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "β "}},
        {"type": "content_block_stop", "index": 2},
        {"type": "message_delta", "delta": {"stop_reason": None, "stop_sequence": None}, "usage": {"output_tokens": 4}},
        {"type": "message_delta", "delta": {"stop_reason": "max_tokens", "stop_sequence": None},
         "usage": {"output_tokens": 7, "output_tokens_details": {"thinking_tokens": 3}}},
        {"type": "message_stop"},
    ]


def _gemini_candidate(*parts, index=0, finish=None):
    return types.Candidate(index=index, finish_reason=finish, content=types.Content(parts=list(parts)))


def _ollama_record(text="", **fields):
    return {"model": "actual", "done": False, "message": {
        "role": "assistant", "content": text, "thinking": "private reasoning",
    }, **fields}


def _ndjson(*records):
    return b"".join(json.dumps(record, ensure_ascii=False).encode() + b"\n" for record in records)


def sample_events(provider):
    if provider == "openai":
        return [
            _openai_chunk(_openai_choice({"content": "alternative"}, index=1), _openai_choice({"content": " α\n"})),
            _openai_chunk(_openai_choice({"content": ""})),
            _openai_chunk(_openai_choice({"content": "β "}, finish="length")),
            _openai_chunk(usage={"prompt_tokens": 0, "completion_tokens": 7, "total_tokens": 7,
                                 "completion_tokens_details": {"reasoning_tokens": 2}}),
        ]
    if provider == "anthropic":
        return [TypeAdapter(RawMessageStreamEvent).validate_python(event) for event in _anthropic_events()]
    if provider == "gemini":
        return [
            types.GenerateContentResponse(model_version="actual", candidates=[
                _gemini_candidate(types.Part(text="alternative"), index=1),
                _gemini_candidate(types.Part(text=" α\n"), types.Part(text="private reasoning", thought=True)),
            ], usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=0)),
            types.GenerateContentResponse(candidates=[_gemini_candidate(types.Part(text="β "), finish="MAX_TOKENS")],
                                          usage_metadata=types.GenerateContentResponseUsageMetadata(
                                              candidates_token_count=7, total_token_count=10, thoughts_token_count=3)),
        ]
    wire = _ndjson(_ollama_record(" α\n"), _ollama_record(""), _ollama_record("β "),
                   _ollama_record(done=True, done_reason="length", prompt_eval_count=0, eval_count=7))
    # Split within UTF-8 and include multiple records in the next transport chunk.
    return [wire[:wire.index("α".encode()) + 1], wire[wire.index("α".encode()) + 1:]]


def sdk_client(provider, source):
    if provider == "openai":
        send = AsyncMock(return_value=source)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=send))), send
    if provider == "anthropic":
        send = AsyncMock(return_value=source)
        return SimpleNamespace(messages=SimpleNamespace(create=send)), send
    send = AsyncMock()

    async def create(**kwargs):
        await send(**kwargs)
        return source.generator()

    return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=create))), send


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,finish,total", [
    ("openai", "length", 7), ("anthropic", "max_tokens", 12), ("gemini", "MAX_TOKENS", 10), ("ollama", "length", 7),
])
async def test_native_stream_order_outbound_options_and_terminal_usage(provider, finish, total):
    if provider == "ollama":
        calls = []
        wire = Wire(sample_events(provider))

        def handler(req):
            calls.append(req)
            return httpx.Response(200, stream=wire)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            chunks = [chunk async for chunk in OllamaAdapter(client=client).stream(REQUEST)]
        assert len(calls) == 1 and calls[0].url.path == "/api/chat"
        assert json.loads(calls[0].content)["stream"] is True and wire.source.closed
    else:
        source = EventSource(sample_events(provider))
        client, send = sdk_client(provider, source)
        chunks = [chunk async for chunk in ADAPTERS[provider](client=client).stream(REQUEST)]
        send.assert_awaited_once()
        options = send.await_args.kwargs
        if provider == "gemini":
            config = options["config"]
            assert config.automatic_continuation is False and config.automatic_function_calling.disable is True
            assert config.http_options.retry_options.attempts == 1
        else:
            assert options["stream"] is True
        if provider == "openai":
            assert options["stream_options"] == {"include_usage": True}
        assert source.closed
    assert [chunk.index for chunk in chunks] == [0, 1, 2]
    assert [chunk.delta for chunk in chunks] == [" α\n", "β ", ""]
    assert all(chunk.provider == provider and chunk.model == "actual" for chunk in chunks)
    assert all((chunk.request_id, chunk.trace_id) == ("rid", "tid") for chunk in chunks)
    final = chunks[-1]
    assert final.terminal and final.outcome == "truncated" and final.finish_reason == finish
    assert final.usage.input_tokens == 0 and final.usage.total_tokens == total
    assert final.usage.output_tokens == 7
    if provider == "openai":
        assert final.usage.raw_usage["completion_tokens_details"]["reasoning_tokens"] == 2
    elif provider == "anthropic":
        assert final.usage.input_tokens_total == 5
        assert final.usage.raw_usage["output_tokens_details"]["thinking_tokens"] == 3
    elif provider == "gemini":
        assert final.usage.raw_usage["thoughts_token_count"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "ollama"])
@pytest.mark.parametrize("non_text", [False, True], ids=["empty-or-blocked", "non-text"])
async def test_terminal_without_answer_text(provider, non_text):
    if provider == "ollama":
        record = _ollama_record(done=True, done_reason="stop")
        record["message"].pop("thinking")
        if non_text:
            record["message"]["tool_calls"] = [{"function": {"name": "private", "arguments": {"secret": "no"}}}]
        wire = Wire([_ndjson(record)])
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, stream=wire))) as http:
            chunks = [chunk async for chunk in OllamaAdapter(client=http).stream(REQUEST)]
        assert wire.source.closed
    else:
        if provider == "openai":
            choice = ({"function_call": {"name": "private", "arguments": "secret"}}, "function_call") if non_text else (
                {"refusal": "private refusal", "content": "restricted"}, "content_filter",
            )
            events = [_openai_chunk(_openai_choice(choice[0], finish=choice[1]))]
        elif provider == "anthropic":
            raw = [_anthropic_events()[0], {
                "type": "message_delta", "delta": {"stop_reason": "tool_use" if non_text else "refusal"},
                "usage": {"output_tokens": 0},
            }, {"type": "message_stop"}]
            events = [TypeAdapter(RawMessageStreamEvent).validate_python(event) for event in raw]
        else:
            events = [types.GenerateContentResponse(candidates=[_gemini_candidate(
                types.Part(function_call=types.FunctionCall(name="private", args={"secret": "no"})), finish="STOP",
            )])] if non_text else [types.GenerateContentResponse(
                prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="SAFETY"),
                candidates=[_gemini_candidate(types.Part(text="restricted"), finish="SAFETY")],
            )]
        source = EventSource(events)
        client, send = sdk_client(provider, source)
        chunks = [chunk async for chunk in ADAPTERS[provider](client=client).stream(REQUEST)]
        send.assert_awaited_once()
        assert source.closed

    assert len(chunks) == 1 and chunks[0].terminal and chunks[0].delta == ""
    assert chunks[0].outcome == ("non_text" if non_text else ("empty" if provider == "ollama" else "blocked"))
    if provider != "anthropic":
        assert chunks[0].usage is None


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect", [False, True], ids=["connection-refused", "redirect"])
async def test_ollama_stream_transport_does_not_follow_redirects_or_retry(redirect):
    calls = []

    def handler(req):
        calls.append(req.url)
        if redirect:
            return httpx.Response(307, headers={"Location": "http://elsewhere.invalid/api/chat"})
        raise httpx.ConnectError("private diagnostic", request=req)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True) as http:
        with pytest.raises(ProviderRequestError if redirect else ProviderUnavailableError) as caught:
            await anext(OllamaAdapter(client=http).stream(REQUEST))
    assert [url.path for url in calls] == ["/api/chat"]
    assert "private" not in caught.value.client_detail


@pytest.mark.asyncio
async def test_gemini_real_sdk_releases_partially_consumed_http_stream(monkeypatch):
    payload = {"modelVersion": "actual", "candidates": [{"index": 0, "content": {"parts": [{"text": "first"}]}}]}
    wire = Wire([b"data: " + json.dumps(payload).encode() + b"\n\n"], stall=True)
    calls = []

    def handler(req):
        calls.append(req.url)
        return httpx.Response(200, stream=wire, headers={"content-type": "text/event-stream"})

    initialize = httpx.AsyncClient.__init__

    def mock_init(client, **options):
        assert options.get("event_hooks", {}).get("response")
        initialize(client, **options, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(httpx.AsyncClient, "__init__", mock_init)
    adapter = GeminiAdapter(api_key="offline-test-key")
    async with aclosing(adapter.stream(ProviderRequest(model="gemini-test", prompt="hi", timeout=2))) as stream:
        assert (await anext(stream)).delta == "first"
        assert not wire.source.closed
    assert wire.source.closed and len(calls) == 1
    assert calls[0].path.endswith(":streamGenerateContent") and calls[0].params.get("alt") == "sse"
    assert adapter._client is None
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_deadline_covers_consumer_pause_even_with_buffered_records():
    wire = Wire(sample_events("ollama"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, stream=wire))) as http:
        request = REQUEST.model_copy(update={"timeout": 0.04})
        async with aclosing(OllamaAdapter(client=http).stream(request)) as stream:
            assert (await anext(stream)).delta == " α\n"
            await asyncio.sleep(0.06)
            with pytest.raises(ProviderTimeoutError):
                await anext(stream)
    assert wire.source.closed


@pytest.mark.asyncio
async def test_stream_close_failure_does_not_replace_cancellation():
    class FailingClose(EventSource):
        async def close(self):
            await super().close()
            raise RuntimeError("transport failed during teardown")

    source = FailingClose(sample_events("openai")[:1], stall=True)
    client, send = sdk_client("openai", source)
    async with aclosing(OpenAIAdapter(client=client).stream(REQUEST)) as stream:
        assert (await anext(stream)).delta == " α\n"
        pending = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert source.closed
    send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "ollama"])
@pytest.mark.parametrize("mode", ["early", "timeout", "cancel", "eof", "error", "before"])
async def test_stream_cleanup_and_no_false_success(provider, mode):
    request = REQUEST.model_copy(update={"timeout": 0.05 if mode == "timeout" else 2.0})
    events = sample_events(provider)[:(2 if provider == "anthropic" else 1)] if mode != "before" else []
    error = RuntimeError("private upstream payload") if mode in {"before", "error"} else None
    stall = mode in {"cancel", "timeout"}
    if provider == "ollama":
        events = [_ndjson(_ollama_record(" α\n"))] if mode != "before" else []
        wire = Wire(events, error=error, stall=stall)
        http = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, stream=wire)))
        adapter = OllamaAdapter(client=http)
        source = wire.source
    else:
        http = None
        source = EventSource(events, error=error, stall=stall)
        client, _ = sdk_client(provider, source)
        adapter = ADAPTERS[provider](client=client)
    try:
        async with aclosing(adapter.stream(request)) as stream:
            if mode != "before":
                assert (await anext(stream)).delta == " α\n"
            if mode == "timeout":
                with pytest.raises(ProviderTimeoutError):
                    await anext(stream)
            elif mode == "cancel":
                task = asyncio.create_task(anext(stream))
                await asyncio.sleep(0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif mode in {"before", "error"}:
                with pytest.raises(ProviderError) as caught:
                    await anext(stream)
                assert "private" not in caught.value.client_detail
            elif mode == "eof":
                final = await anext(stream)
                assert final.terminal and final.outcome == "incomplete" and final.usage is None
        assert source.closed
    finally:
        if http is not None:
            await http.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [
    pytest.param(b"not json\n", id="invalid-json"),
    pytest.param(b"{}\n", id="invalid-shape"),
    pytest.param(b'{"error":"private error"}\n', id="upstream-error"),
    pytest.param(b"x" * (256 * 1024 + 1), id="over-limit"),
])
async def test_ollama_rejects_bad_or_oversized_records(data):
    wire = Wire([data[:100], data[100:]])
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, stream=wire))) as client:
        with pytest.raises(ProviderExecutionError) as caught:
            await anext(OllamaAdapter(client=client).stream(REQUEST))
    assert wire.source.closed and "private" not in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "ollama"])
async def test_stream_control_cannot_be_overridden(provider, monkeypatch):
    adapter = ADAPTERS[provider]()
    acquire = AsyncMock()
    monkeypatch.setattr(adapter, "_get_client", acquire)
    with pytest.raises(ProviderError):
        await anext(adapter.stream(REQUEST.model_copy(update={"extra_params": {"StReAm": True}})))
    acquire.assert_not_called()
