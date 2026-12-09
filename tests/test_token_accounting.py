from copy import deepcopy
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from anthropic.types import CacheCreation, Message
from google.genai import types
from openai.types.completion_usage import PromptTokensDetails
from openai.types.chat import ChatCompletion

from llm_cost_router.cost.accounting import TokenQuantity, account_input, account_tokens, prepare_accounting
from llm_cost_router.cost.pricing import DEFAULT_PRICING, PricingContext, PricingRegistry
from llm_cost_router.providers.interface import ProviderResponse, ProviderResponseChunk, TokenUsage
from llm_cost_router.providers.usage import normalize_usage
from test_pricing_registry import CONTEXT, START, record
from test_provider_streaming import ADAPTERS, REQUEST, EventSource, Wire, sample_events, sdk_client


@pytest.mark.parametrize(("provider", "model", "native", "raw", "expected"), [
    ("openai", "gpt-4o-mini", 1000, {"prompt_tokens_details": {"cached_tokens": 400}}, (600, 400, None, 1000)),
    ("anthropic", "claude", 600, {"cache_read_input_tokens": 400, "cache_creation_input_tokens": 100},
     (600, 400, 100, 1100)),
    ("gemini", "gemini", 1000, {"cached_content_token_count": 400, "tool_use_prompt_token_count": 3},
     (600, 400, None, 1000)),
    ("ollama", "local", 1000, {"prompt_eval_cached_count": 400}, (None, None, None, 1000)),
])
def test_input_provider_mappings_preserve_native_and_inclusive(provider, model, native, raw, expected):
    usage = normalize_usage(provider, input_tokens=native, output_tokens=200, raw_usage=raw)
    before = deepcopy(usage)
    evidence = account_input(provider, model, usage)
    item = evidence.input
    assert (item.standard.count, item.cached_read.count, item.cache_creation.count, item.inclusive.count) == expected
    assert item.native == TokenQuantity(native, "reported")
    assert evidence.provider == provider and evidence.native_model == model
    assert not evidence.inconsistencies
    if provider == "ollama":
        assert item.local_cached_prompt == TokenQuantity(400, "reported")
        assert item.local_uncached_prompt == TokenQuantity(600, "derived")
    if provider == "gemini":
        assert item.tool_prompt == TokenQuantity(3, "reported")
        assert "gemini_tool_prompt_allocation_unresolved" in evidence.limitations
    assert usage == before


@pytest.mark.parametrize(("provider", "model", "raw"), [
    ("openai", "gpt-4o", {"prompt_tokens_details": {"cached_tokens": 0}}),
    ("gemini", "gemini", {"cached_content_token_count": 0}),
    ("anthropic", "claude", {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}),
])
def test_input_explicit_zero(provider, model, raw):
    usage = normalize_usage(provider, input_tokens=0, output_tokens=None, raw_usage=raw)
    item = account_input(provider, model, usage).input
    assert item.standard.count == item.cached_read.count == 0
    assert item.native.source == item.cached_read.source == "reported"


@pytest.mark.parametrize(("provider", "model"), [("openai", "gpt-4o"), ("gemini", "gemini"), ("ollama", "local")])
def test_input_missing_not_inferred_from_inclusive_count(provider, model):
    item = account_input(provider, model, TokenUsage(input_tokens=1000)).input
    assert item.native.count == item.inclusive.count == 1000
    assert item.cached_read.count is None and item.standard.count is None
    assert "usage_missing" in account_input(provider, model, None).limitations


@pytest.mark.parametrize(("provider", "raw", "inclusive", "issue"), [
    ("openai", {"prompt_tokens_details": {"cached_tokens": 101}}, 100, "conflict:openai_prompt_cache_subset"),
    ("gemini", {"cached_content_token_count": 101}, 100, "conflict:gemini_prompt_cache_subset"),
    ("ollama", {"prompt_eval_cached_count": 101}, 100, "conflict:ollama_prompt_cache_subset"),
    ("anthropic", {"cache_read_input_tokens": 30, "cache_creation_input_tokens": 10}, 130,
     "conflict:input_tokens_total"),
])
def test_input_contradictory_counts_remain_visible(provider, raw, inclusive, issue):
    observed = TokenUsage(input_tokens=100, input_tokens_total=inclusive, raw_usage=raw)
    evidence = account_input(provider, "gpt-4o", observed)
    assert issue in evidence.inconsistencies and evidence.input.native.count == 100
    if provider != "anthropic":
        assert evidence.input.standard.count is None


@pytest.mark.parametrize("bad", [-1, True, 2.5, "0", [1]])
def test_input_invalid_types_are_not_counts(bad):
    usage = TokenUsage.model_construct(input_tokens=bad, raw_usage={"prompt_tokens_details": {"cached_tokens": bad}})
    evidence = account_input("openai", "gpt-4o", usage)
    assert evidence.input.native.count is None and evidence.input.cached_read.count is None
    assert evidence.inconsistencies == ("invalid:input_tokens", "invalid:prompt_tokens_details.cached_tokens")


def test_input_unrecognized_provider_and_anthropic_partial_usage():
    unknown = account_input("other", "configured", TokenUsage(input_tokens=27))
    assert unknown.input.native.count == 27 and unknown.input.standard.count is None
    assert unknown.limitations == ("unsupported_provider",)
    partial = account_input("anthropic", "claude", TokenUsage(input_tokens=27, raw_usage={"cache_read_input_tokens": 0}))
    assert partial.input.standard.count == 27 and partial.input.cached_read.count == 0
    assert partial.input.inclusive.count is None and partial.input.cache_creation.count is None


def test_input_reject_malformed_usage_without_affecting_response():
    usage = TokenUsage.model_construct(input_tokens=0, raw_usage="invalid")
    evidence = account_input("gemini", "gemini", usage)
    assert evidence.input.native == TokenQuantity(0, "reported")
    assert evidence.inconsistencies == ("malformed_raw_usage",)


def test_input_conflict_between_native_and_mirrored_field():
    evidence = account_input("openai", "gpt-4o", TokenUsage(input_tokens=100, raw_usage={"prompt_tokens": 99}))
    assert evidence.input.native.count == 100
    assert evidence.inconsistencies == ("conflict:input_tokens",)



@pytest.mark.parametrize(("provider", "raw", "standard", "reasoning"), [
    ("openai", {"completion_tokens_details": {"reasoning_tokens": 200, "rejected_prediction_tokens": 25}}, 500, 200),
    ("anthropic", {"output_tokens_details": {"thinking_tokens": 200},
                   "server_tool_use": {"web_search_requests": 1}}, 500, 200),
    ("gemini", {"thoughts_token_count": 200, "tool_use_prompt_token_count": 17}, 700, 200),
    ("gemini", {"tool_use_prompt_token_count": 17}, None, None),
    ("ollama", {}, None, None),
])
def test_output_reasoning_allocation_and_observed_total(provider, raw, standard, reasoning):
    total = 1717 if provider == "gemini" else 1500
    usage = normalize_usage(provider, input_tokens=1000, output_tokens=500, reported_total=total, raw_usage=raw)
    before = deepcopy(usage)
    result = account_tokens(provider, "model", usage)
    assert (result.output.native.count, result.output.standard.count, result.output.reasoning.count) == (500, standard, reasoning)
    assert result.total_tokens == total and result.total_source == "reported"
    assert not result.inconsistencies and usage == before
    if provider == "anthropic":
        assert result.web_search_requests == 1 and "anthropic_server_tool_charges_separate" in result.limitations
    if provider == "openai":
        assert result.output.rejected_prediction.count == 25


@pytest.mark.parametrize("outcome", ["completed", "truncated", "blocked", "empty", "incomplete", "non_text"])
def test_output_accounting_uses_usage_independently_of_outcome(outcome):
    usage = TokenUsage(output_tokens=0)
    response = ProviderResponse(provider="anthropic", model="claude", content="", usage=usage, metadata={"outcome": outcome})
    result = account_tokens(response.provider, response.model, response.usage)
    assert result.output.standard == TokenQuantity(0, "reported")
    assert result.total_tokens is None


def test_output_no_final_usage_for_interrupted_stream():
    delta = ProviderResponseChunk(delta="already delivered", provider="openai", model="gpt-4o")
    evidence = account_tokens("openai", "gpt-4o", delta.usage)
    assert evidence.output.native.count is None and evidence.output.standard.count is None
    assert evidence.total_tokens is None and "usage_missing" in evidence.limitations


@pytest.mark.parametrize(("provider", "raw"), [
    ("openai", {"completion_tokens_details": {"reasoning_tokens": 8}}),
    ("anthropic", {"output_tokens_details": {"thinking_tokens": 8}}),
    ("gemini", {"thoughts_token_count": 8}),
])
def test_output_contradictory_components_preserve_observed_quantity(provider, raw):
    usage = TokenUsage(input_tokens=0, output_tokens=7, total_tokens=7, total_source="reported", raw_usage=raw)
    item = account_tokens(provider, "model", usage)
    assert item.output.native.count == 7 and item.total_tokens == 7
    assert item.inconsistencies


def test_output_mixed_gemini_modalities_and_malformed_counters():
    usage = TokenUsage(output_tokens=20, raw_usage={
        "thoughts_token_count": 5,
        "candidates_tokens_details": [{"modality": "IMAGE", "token_count": 4}, {"modality": "TEXT", "token_count": True}],
    })
    result = account_tokens("gemini", "model", usage)
    assert result.output.standard.count is None
    assert "nontext_output_usage" in result.limitations
    assert "invalid:candidates_tokens_details.token_count" in result.inconsistencies


def test_output_no_inference_from_total_or_breakdown():
    usage = TokenUsage(input_tokens=300, total_tokens=500, raw_usage={"thoughts_token_count": 200})
    result = account_tokens("gemini", "model", usage)
    assert result.total_tokens == 500 and result.total_source is None
    assert result.output.native.count is None and result.output.standard.count is None


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "ollama"])
async def test_streaming_and_unary_adapters_share_accounting(provider):
    if provider == "ollama":
        def handler(request):
            response = {
                "model": "actual", "done": True, "done_reason": "length",
                "message": {"role": "assistant", "content": "answer"}, "prompt_eval_count": 5,
                "eval_count": 7, "prompt_eval_cached_count": 4,
            }
            if json.loads(request.content)["stream"]:
                return httpx.Response(200, stream=Wire([json.dumps(response).encode() + b"\n"]))
            return httpx.Response(200, json=response)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            adapter = ADAPTERS[provider](client=http)
            unary = await adapter.complete(REQUEST)
            chunks = [chunk async for chunk in adapter.stream(REQUEST)]
    else:
        events = sample_events(provider)
        client, send = sdk_client(provider, EventSource(events))
        if provider == "openai":
            events[-1].usage.prompt_tokens_details = PromptTokensDetails(cached_tokens=0, cache_write_tokens=0)
            unary_response = ChatCompletion.model_validate({
                "id": "fixture", "model": "actual", "created": 1, "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "answer"}, "finish_reason": "length"}],
                "usage": events[-1].usage,
            })
            send.side_effect = [unary_response, send.return_value]
        elif provider == "anthropic":
            events[0].message.usage.cache_creation = CacheCreation(ephemeral_5m_input_tokens=1, ephemeral_1h_input_tokens=2)
            data = events[0].message.model_dump(mode="json")
            data.update(stop_reason="max_tokens", content=[{"type": "text", "text": "answer"}])
            data["usage"].update(events[-2].usage.model_dump(mode="json", exclude_none=True))
            send.side_effect = [Message.model_validate(data), send.return_value]
        else:
            events[0].usage_metadata.cached_content_token_count = 0
            events[0].usage_metadata.tool_use_prompt_token_count = 0
            data = events[0].usage_metadata.model_dump(exclude_none=True)
            data.update(events[1].usage_metadata.model_dump(exclude_none=True))
            client.aio.models.generate_content = AsyncMock(return_value=types.GenerateContentResponse(
                model_version="actual", candidates=events[-1].candidates, usage_metadata=data,
            ))
        adapter = ADAPTERS[provider](client=client)
        unary = await adapter.complete(REQUEST)
        chunks = [chunk async for chunk in adapter.stream(REQUEST)]

    assert unary.usage is not None and chunks[-1].usage is not None
    result = account_tokens(provider, unary.model, unary.usage)
    assert result == account_tokens(provider, unary.model, chunks[-1].usage)
    assert not result.inconsistencies
    if provider == "ollama":
        assert result.input.local_cached_prompt.count == 4 and result.input.local_uncached_prompt.count == 1
    else:
        assert result.cache_allocation_complete



@pytest.mark.parametrize(("aggregate", "details", "expected", "complete", "conflict"), [
    (100, {"ephemeral_5m_input_tokens": 60, "ephemeral_1h_input_tokens": 40}, (100, 60, 40), True, False),
    (None, {"ephemeral_5m_input_tokens": 60, "ephemeral_1h_input_tokens": 40}, (100, 60, 40), True, False),
    (100, {"ephemeral_5m_input_tokens": 60}, (100, 60, None), False, False),
    (100, None, (100, None, None), False, False),
    (0, None, (0, None, None), True, False),
    (100, {"ephemeral_5m_input_tokens": 80, "ephemeral_1h_input_tokens": 40}, (100, 80, 40), False, True),
    (100, {"ephemeral_5m_input_tokens": 60, "ephemeral_1h_input_tokens": 30}, (100, 60, 30), False, True),
    (100, {"ephemeral_5m_input_tokens": 101}, (100, 101, None), False, True),
])
def test_cache_anthropic_durations_partition_aggregate(aggregate, details, expected, complete, conflict):
    usage = normalize_usage("anthropic", input_tokens=600, output_tokens=200, raw_usage={
        "cache_creation_input_tokens": aggregate, "cache_read_input_tokens": 400, "cache_creation": details,
    })
    result = account_tokens("anthropic", "claude", usage)
    cache = result.input
    assert (cache.cache_creation.count, cache.cache_write_5m.count, cache.cache_write_1h.count) == expected
    assert cache.cache_creation.source == ("derived" if aggregate is None else "reported")
    assert cache.inclusive.count == 1000 + expected[0] and cache.standard.count == 600
    assert result.cache_allocation_complete is complete
    assert ("conflict:anthropic_cache_write_durations" in result.inconsistencies) is conflict
    assert usage.raw_usage["cache_creation"] == details


def test_cache_openai_paid_writes_are_not_assumed_to_partition_chat_input():
    usage = TokenUsage(input_tokens=1000, output_tokens=200, raw_usage={
        "prompt_tokens_details": {"cached_tokens": 400, "cache_write_tokens": 200},
    })
    result = account_tokens("openai", "other", usage)
    assert result.input.cache_creation.count == 200 and result.input.cached_read.count == 400
    assert result.input.standard.count is None and not result.cache_allocation_complete
    assert "openai_cache_write_allocation_unresolved" in result.limitations


def test_cache_gemini_processing_counts_do_not_reveal_storage():
    usage = normalize_usage("gemini", input_tokens=1000, output_tokens=200, raw_usage={
        "cached_content_token_count": 400, "thoughts_token_count": 0, "tool_use_prompt_token_count": 0,
        "cache_tokens_details": [{"modality": "TEXT", "token_count": 400}],
    })
    result = account_tokens("gemini", "model", usage)
    assert result.input.standard.count == 600 and result.input.cached_read.count == 400
    assert result.cache_allocation_complete and result.token_quantities_complete
    assert result.cache_storage_usage_unobserved


def test_cache_gemini_unknown_and_mixed_modality_allocations_block_text_pricing():
    usage = normalize_usage("gemini", input_tokens=1000, output_tokens=200, raw_usage={
        "cached_content_token_count": 400, "thoughts_token_count": 0, "tool_use_prompt_token_count": 0,
        "prompt_tokens_details": [{"modality": "AUDIO", "token_count": 5}],
    })
    result = account_tokens("gemini", "model", usage)
    assert result.input.cached_read.count == 400 and result.input.standard.count is None
    assert not result.cache_allocation_complete and not result.token_quantities_complete
    assert "nontext_input_usage" in result.limitations
    registry = PricingRegistry(records=(record(provider="gemini", native_model="model"),))
    basis = prepare_accounting("gemini", "model", usage, registry=registry, at=START, context=CONTEXT)
    assert basis.price.status == "conditions_unresolved" and not basis.ready_for_token_pricing


def test_cache_ollama_reported_reuse_remains_operational():
    usage = normalize_usage("ollama", input_tokens=1000, output_tokens=200, raw_usage={"prompt_eval_cached_count": 0})
    result = prepare_accounting(
        "ollama", "local", usage, registry=DEFAULT_PRICING, at=START,
        context=PricingContext(execution="operator_confirmed_local"),
    )
    assert result.price.status == "local_no_api_charge"
    assert result.usage.input.local_cached_prompt == TokenQuantity(0, "reported")
    assert result.usage.input.local_uncached_prompt == TokenQuantity(1000, "derived")
    assert result.usage.input.cached_read.count is None and not result.ready_for_token_pricing


@pytest.mark.parametrize(("cached_rate", "ready"), [(None, False), ("0", True), ("1.25", True)])
def test_cache_requires_known_rate_when_count_positive(cached_rate, ready):
    price = record(rates={"standard_input": "1", "standard_output": "2", "cached_input": cached_rate})
    usage = normalize_usage("openai", input_tokens=1000, output_tokens=200, raw_usage={
        "prompt_tokens_details": {"cached_tokens": 400},
    })
    registry = PricingRegistry(records=(price,))
    before = deepcopy(usage)
    serialized = registry.model_dump_json()
    result = prepare_accounting("openai", "gpt-4o", usage, registry=registry, at=START, context=CONTEXT)
    assert result.price.record is price and result.usage.input.standard.count == 600
    assert result.required_rates == ("standard_input", "standard_output", "cached_input")
    assert result.missing_rates == (() if ready else ("cached_input",))
    assert result.ready_for_token_pricing is ready
    assert usage == before and registry.model_dump_json() == serialized


def test_cache_compatibility_prices_only_anthropic_duration_buckets():
    price = record(provider="anthropic", native_model="claude", rates={
        "standard_input": "1", "standard_output": "2", "cached_input": "0.1", "cache_write_5m": "1.25", "cache_write_1h": "2",
    })
    usage = normalize_usage("anthropic", input_tokens=600, output_tokens=200, raw_usage={
        "cache_read_input_tokens": 400, "cache_creation_input_tokens": 100,
        "cache_creation": {"ephemeral_5m_input_tokens": 60, "ephemeral_1h_input_tokens": 40},
    })
    registry = PricingRegistry(records=(price,))
    result = prepare_accounting("anthropic", "claude", usage, registry=registry, at=START, context=CONTEXT)
    assert result.required_rates == ("standard_input", "standard_output", "cached_input", "cache_write_5m", "cache_write_1h")
    assert result.ready_for_token_pricing
    partial = usage.model_copy(update={"raw_usage": {
        **usage.raw_usage, "cache_creation": {"ephemeral_5m_input_tokens": 60},
    }})
    result = prepare_accounting("anthropic", "claude", partial, registry=registry, at=START, context=CONTEXT)
    assert not result.ready_for_token_pricing and result.usage.input.cache_creation.count == 100


@pytest.mark.parametrize("raw", [
    {"service_tier": "priority"}, {"inference_geo": "us"}, {"speed": "fast"},
])
def test_cache_pricing_conditions_cannot_override_reported_anthropic_facts(raw):
    price = record(provider="anthropic", native_model="claude")
    usage = normalize_usage("anthropic", input_tokens=5, output_tokens=1, raw_usage={
        "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, **raw,
    })
    result = prepare_accounting("anthropic", "claude", usage, registry=PricingRegistry(records=(price,)),
                                at=START, context=CONTEXT)
    assert result.usage.cache_allocation_complete
    assert result.price.status == "conditions_unresolved" and not result.ready_for_token_pricing
    assert all(usage.raw_usage[key] == value for key, value in raw.items())


def test_cache_zero_quantity_needs_no_rate_but_missing_quantity_remains_unpriceable():
    registry = PricingRegistry(records=(record(),))
    zero = TokenUsage(input_tokens=0, output_tokens=0, raw_usage={"prompt_tokens_details": {"cached_tokens": 0}})
    complete = prepare_accounting("openai", "gpt-4o", zero, registry=registry, at=START, context=CONTEXT)
    assert complete.ready_for_token_pricing and not complete.required_rates
    unknown = prepare_accounting("openai", "gpt-4o", TokenUsage(input_tokens=0, output_tokens=0),
                                 registry=registry, at=START, context=CONTEXT)
    assert not unknown.ready_for_token_pricing and unknown.usage.input.cached_read.count is None


def test_price_prompt_size_conflicting_with_reported_inclusive_size_remains_unresolved():
    usage = TokenUsage(input_tokens=200, output_tokens=5, raw_usage={"prompt_tokens_details": {"cached_tokens": 0}})
    basis = prepare_accounting("openai", "gpt-4o", usage, registry=PricingRegistry(records=(record(),)),
                               at=START, context=CONTEXT.model_copy(update={"prompt_tokens": 100}))
    assert basis.usage.token_quantities_complete
    assert basis.price.status == "conditions_unresolved" and not basis.ready_for_token_pricing
