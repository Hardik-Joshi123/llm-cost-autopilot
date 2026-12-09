from datetime import timedelta
from decimal import Decimal, localcontext

import pytest
from pydantic import TypeAdapter

from llm_cost_router.cost.calculation import ActualCost, calculate_actual_cost
from llm_cost_router.cost.money import token_charge
from llm_cost_router.cost.pricing import PricingContext, PricingRegistry
from llm_cost_router.providers.interface import ProviderResponse, TokenUsage
from llm_cost_router.providers.normalization import normalize_response
from llm_cost_router.providers.usage import normalize_usage
from test_pricing_activation import CONTEXT, START
from test_pricing_registry import conditions, record
from test_provider_streaming import REQUEST


def config(provider="openai", model="gpt-4o", **updates):
    return record(provider=provider, native_model=model, **{
        "rates": {
            "standard_input": "2", "standard_output": "8", "cached_input": "0.5",
            "cache_write_5m": "3", "cache_write_1h": "4", "cache_write": "1000",
        },
        **updates,
    })


def calculate(provider, model, usage, *, price=None, context=CONTEXT, registry=None, returned=None):
    if registry is None:
        registry = PricingRegistry(records=(price or config(provider, model),))
    return calculate_actual_cost(provider, model, returned or model, usage, registry=registry,
                                 context=context, started_at=START)


def usage_with_cached_prompt(output=200):
    return normalize_usage("openai", input_tokens=1000, output_tokens=output, raw_usage={
        "prompt_tokens_details": {"cached_tokens": 400},
    })


def test_actual_openai_cached_and_uncached_components_and_serialization():
    usage = usage_with_cached_prompt()
    snapshot = usage.model_dump()
    result = calculate("openai", "gpt-4o", usage)
    assert result.status == "calculated" and result.total == Decimal("0.0030")
    assert {item.category: item.amount for item in result.components} == {
        "standard_input": Decimal("0.0012"), "cached_input": Decimal("0.0002"), "standard_output": Decimal("0.0016"),
    }
    assert result.price.record is not None and result.price.record.id == "first"
    assert result.currency == "USD" and result.scope == "foreground_api_token_charges"
    assert usage.model_dump() == snapshot
    serialized = TypeAdapter(ActualCost).dump_python(result, mode="json")
    assert Decimal(serialized["total"]) == Decimal("0.0030") and isinstance(serialized["total"], str)


def test_actual_openai_reasoning_is_included_and_paid_writes_unresolved():
    usage = normalize_usage("openai", input_tokens=1000, output_tokens=500, raw_usage={
        "prompt_tokens_details": {"cached_tokens": 400, "cache_write_tokens": 100},
        "completion_tokens_details": {"reasoning_tokens": 200},
    })
    result = calculate("openai", "gpt-4o", usage)
    assert result.status == "partial" and result.total is None
    assert result.usage.input.cache_creation.count == 100
    assert result.usage.input.cached_read.count == 400
    assert result.usage.output.reasoning.count == 200
    assert result.subtotal == Decimal("0.004")


@pytest.mark.parametrize(("details", "expected", "status"), [
    ({"ephemeral_5m_input_tokens": 60, "ephemeral_1h_input_tokens": 40}, "0.00334", "calculated"),
    ({"ephemeral_5m_input_tokens": 60}, "0.00318", "partial"),
])
def test_actual_anthropic_disjoint_ttl_components(details, expected, status):
    usage = normalize_usage("anthropic", input_tokens=600, output_tokens=200, raw_usage={
        "cache_read_input_tokens": 400, "cache_creation_input_tokens": 100, "cache_creation": details,
        "server_tool_use": {"web_search_requests": 2}, "output_tokens_details": {"thinking_tokens": 100},
    })
    result = calculate("anthropic", "claude", usage)
    assert result.status == status and result.subtotal == Decimal(expected)
    assert result.total == (Decimal(expected) if status == "calculated" else None)
    assert "cache_write" not in {item.category for item in result.components}
    assert result.separate_charges == ("server_tool_charges",)


@pytest.mark.parametrize(("thoughts", "tool", "expected", "status"), [
    (200, 0, "0.0070", "calculated"), (200, 15, "0.0070", "partial"), (None, 0, "0.0054", "partial"),
])
def test_actual_gemini_candidate_thought_and_separate_evidence(thoughts, tool, expected, status):
    usage = normalize_usage("gemini", input_tokens=1000, output_tokens=500, raw_usage={
        "cached_content_token_count": 400, "thoughts_token_count": thoughts, "tool_use_prompt_token_count": tool,
    })
    result = calculate("gemini", "exact-native", usage)
    assert result.status == status and result.subtotal == Decimal(expected)
    assert (result.total is None) == (status == "partial")
    assert "cache_storage_unobserved" in result.separate_charges
    if thoughts is None:
        output = next(item for item in result.components if item.category == "standard_output")
        assert output.tokens == 500 and output.quantity_is_partial


def test_actual_ollama_zero_api_charge_requires_trusted_local_execution():
    usage = normalize_usage("ollama", input_tokens=1000, output_tokens=200, raw_usage={"prompt_eval_cached_count": 400})
    unconfirmed = calculate("ollama", "local:latest", usage, context=PricingContext())
    confirmed = calculate("ollama", "local:latest", usage, context=PricingContext(execution="operator_confirmed_local"))
    assert unconfirmed.status == "unsupported_conditions" and unconfirmed.total is None
    assert confirmed.status == "local_no_api_charge" and confirmed.total == 0
    assert confirmed.price.record is None and confirmed.separate_charges == ("infrastructure_cost_unobserved",)
    assert confirmed.usage.input.local_uncached_prompt.count == 600 and confirmed.usage.output.native.count == 200
    unresolved = calculate("ollama", "local:latest", None, context=PricingContext(execution="operator_confirmed_local"))
    assert unresolved.status == "missing_usage" and unresolved.total is None


@pytest.mark.parametrize(("usage", "status", "subtotal"), [
    (None, "missing_usage", None),
    (TokenUsage(), "incomplete_usage", None),
    (TokenUsage(input_tokens=1000, output_tokens=200), "partial", Decimal("0.0016")),
    (TokenUsage(input_tokens=0, output_tokens=0, raw_usage={"prompt_tokens_details": {"cached_tokens": 0}}),
     "calculated", Decimal(0)),
    (TokenUsage(input_tokens=1, output_tokens=200, raw_usage={"prompt_tokens_details": {"cached_tokens": 3}}),
     "inconsistent_usage", None),
    (TokenUsage.model_construct(input_tokens=True), "inconsistent_usage", None),
])
def test_actual_missing_zero_partial_and_inconsistent_states(usage, status, subtotal):
    result = calculate("openai", "gpt-4o", usage)
    assert result.status == status and result.subtotal == subtotal
    assert result.total == (subtotal if status == "calculated" else None)


def test_actual_missing_rates_and_conditions_never_become_free():
    incomplete_price = config(rates={"standard_input": "0", "standard_output": "8"})
    result = calculate("openai", "gpt-4o", usage_with_cached_prompt(), price=incomplete_price)
    assert result.status == "partial" and result.total is None and result.subtotal == Decimal("0.0016")
    assert "missing_rate:cached_input" in result.reasons
    assert calculate("openai", "gpt-4o", usage_with_cached_prompt(),
                     registry=PricingRegistry(records=())).status == "unresolved_pricing"
    for tier in ("priority", "unknown", "conflict"):
        usage = usage_with_cached_prompt()
        usage.raw_usage["openai_service_tier"] = tier
        result = calculate("openai", "gpt-4o", usage)
        assert result.status == "unsupported_conditions" and result.subtotal is None


def test_actual_price_uses_observed_prompt_band_and_dispatch_time():
    end = START + timedelta(hours=1)
    price = config(id="old", effective_until=end, conditions=conditions(min_prompt_tokens=1000))
    new = config(id="new", effective_from=end)
    registry = PricingRegistry(records=(price, new))
    usage = usage_with_cached_prompt()
    result = calculate("openai", "gpt-4o", usage, registry=registry)
    assert result.price.record is price and result.context.prompt_tokens == 1000
    later = calculate_actual_cost("openai", "gpt-4o", "gpt-4o", usage,
                                  registry=registry, context=CONTEXT, started_at=end)
    assert later.price.record is new


def test_actual_uses_exact_returned_identity_without_falling_back():
    usage = usage_with_cached_prompt()
    unrelated = calculate("openai", "gpt-4o", usage, returned="gpt-4o-2024-08-06")
    assert unrelated.total is None and unrelated.price.record is None
    exact = config(model="gpt-4o-2024-08-06", id="snapshot")
    result = calculate("openai", "gpt-4o", usage, returned=exact.native_model,
                       registry=PricingRegistry(records=(config(), exact)))
    assert result.price.record is exact and result.requested_model == "gpt-4o"
    assert result.returned_model == exact.native_model
    absent = calculate_actual_cost("openai", "gpt-4o", None, usage, registry=PricingRegistry(records=(config(),)),
                                   context=CONTEXT, started_at=START)
    assert absent.status == "model_unresolved" and absent.subtotal is None


def test_reported_model_evidence_does_not_change_normalized_serialization():
    result = normalize_response(provider="openai", request=REQUEST, model=None, content="", finish_reason="stop",
                                latency_ms=1, usage=None, raw_response=None)
    assert result.model == REQUEST.model and result.reported_model is None
    assert "reported_model" not in result.model_dump()


@pytest.mark.parametrize("outcome", ["blocked", "truncated", "empty", "incomplete", "non_text"])
def test_actual_charge_depends_on_billing_evidence_not_text_outcome(outcome):
    reply = ProviderResponse(provider="openai", model="gpt-4o", reported_model="gpt-4o",
                             usage=usage_with_cached_prompt(), metadata={"outcome": outcome}, content="")
    result = calculate_actual_cost(reply.provider, "gpt-4o", reply.reported_model, reply.usage,
                                   registry=PricingRegistry(records=(config(),)), context=CONTEXT, started_at=START)
    assert result.total == Decimal("0.0030")


def test_actual_money_is_exact_at_low_ambient_precision_and_never_uses_network(monkeypatch):
    import socket

    def unexpected(*_args, **_kwargs):
        raise AssertionError("No network expected")

    monkeypatch.setattr(socket, "create_connection", unexpected)
    rates = {"standard_input": "123456789123456789.123456789123456789",
             "standard_output": "0.000000000000000000000000000000001", "cached_input": "0"}
    usage = normalize_usage("openai", input_tokens=1_000_000, output_tokens=1, raw_usage={
        "prompt_tokens_details": {"cached_tokens": 0},
    })
    with localcontext() as ctx:
        ctx.prec = 3
        result = calculate("openai", "gpt-4o", usage, price=config(rates=rates))
    assert result.total == Decimal("123456789123456789.123456789123456789000000000000000000001")


@pytest.mark.parametrize("bad", [Decimal("-1"), Decimal("Infinity"), Decimal("NaN"), 0.5])
def test_actual_rejects_invalid_money_values(bad):
    with pytest.raises(ValueError):
        token_charge(10, bad)
