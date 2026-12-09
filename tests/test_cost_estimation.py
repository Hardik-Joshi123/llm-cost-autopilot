from datetime import timedelta
from decimal import Decimal, localcontext

import pytest
from pydantic import ValidationError

from llm_cost_router.cost.activation import PricingConfiguration
from llm_cost_router.cost.estimation import EstimateAssumptions, estimate_cost
from llm_cost_router.cost.pricing import DEFAULT_PRICING, PricingRegistry
from llm_cost_router.models.registry import get_model
from llm_cost_router.providers.interface import ProviderRequest
from test_pricing_activation import CONTEXT, END, START, activation
from test_pricing_registry import record

MODEL = get_model("gpt-4o-mini")


def estimate(prompt="hello", *, model=MODEL, registry=DEFAULT_PRICING, at=START, assumptions=None, **fields):
    request = ProviderRequest.model_validate({"model": model.provider_model_name, "prompt": prompt, **fields})
    return estimate_cost(
        model, request, registry=registry, context=CONTEXT, at=at, assumptions=assumptions or EstimateAssumptions(),
    )


def pricing(**rates):
    return PricingRegistry(records=(record(
        native_model=MODEL.provider_model_name,
        rates={"standard_input": "2", "standard_output": "8", "cached_input": "0.5", **rates},
    ),))


@pytest.mark.parametrize("prompt", ["x", "if x >= 1: x -= 1\n" * 30, "안녕하세요🌿 हिन्दी 日本語", "x" * 100000],
                         ids=["minimal", "code", "multilingual", "long"])
def test_input_estimation_is_deterministic_with_unicode_and_code(prompt):
    result = estimate(prompt)
    assert result == estimate(prompt)
    assert result.input_method == "utf8_bytes_v1"
    assert result.input_tokens > (len(prompt.encode("utf8")) + 2) // 3


def test_estimate_structured_messages_include_roles_names_and_system():
    from llm_cost_router.providers.interface import ChatMessage

    messages = [ChatMessage.model_validate({"role": role, "content": content, "name": name})
                for role, content, name in [("user", "hello", None), ("assistant", "world", "helper"), ("user", "continue", None)]]
    request = ProviderRequest(model=MODEL.provider_model_name, messages=messages, system_instruction="Write in 日本語.")
    snapshot = request.model_dump()
    result = estimate_cost(MODEL, request, registry=DEFAULT_PRICING, context=CONTEXT, at=START)
    assert result.input_tokens > estimate(None, messages=messages).input_tokens > estimate("hello").input_tokens
    assert request.model_dump() == snapshot and request.messages == messages


@pytest.mark.parametrize(("limit", "model_cap", "expected", "basis", "quantity"), [
    (12, 20, None, "request_limit", 12),
    (None, 20, None, "model_limit", 20),
    (12, 20, 10, "expected", 10),
    (None, 20, 0, "expected", 0),
    (None, None, None, "unknown", None),
])
def test_estimate_output_scenarios(limit, model_cap, expected, basis, quantity):
    result = estimate(model=MODEL.model_copy(update={"max_output_tokens": model_cap}), max_tokens=limit,
                      registry=pricing(), assumptions=EstimateAssumptions(expected_output_tokens=expected))
    assert (result.output_basis, result.output_tokens) == (basis, quantity)
    assert (result.total is None) == (basis == "unknown")
    if basis == "unknown":
        assert result.status == "partial" and result.subtotal is not None


@pytest.mark.parametrize(("alias", "control"), [
    ("gpt-4o", "chat_completions_output_control"),
    ("claude-haiku-4-5", "messages_max_tokens"),
    ("gemini-3-flash", "generate_content_max_output_tokens"),
])
def test_estimate_exposes_provider_output_control(alias, control):
    assert estimate(model=get_model(alias)).output_control == control


@pytest.mark.parametrize("kwargs", [
    {"max_tokens": 100000}, {"max_tokens": 4, "assumptions": EstimateAssumptions(expected_output_tokens=5)},
    {"assumptions": EstimateAssumptions(hypothetical_cached_input_tokens=999)},
])
def test_reject_impossible_estimate_scenario(kwargs):
    with pytest.raises(ValueError):
        estimate(**kwargs)


def test_estimate_uses_only_validated_counts():
    with pytest.raises(ValidationError):
        EstimateAssumptions.model_validate({"expected_output_tokens": True})


def test_estimate_cache_hypothesis_separates_subsets_and_missing_rates():
    uncached = estimate(registry=pricing(), max_tokens=200)
    cached = estimate(registry=pricing(), max_tokens=200,
                      assumptions=EstimateAssumptions(hypothetical_cached_input_tokens=4))
    assert uncached.cache_scenario == "no_cache" and cached.cache_scenario == "hypothetical_read"
    assert cached.total is not None and uncached.total is not None
    assert uncached.total - cached.total == Decimal("0.000006")
    incomplete = estimate(registry=pricing(cached_input=None), max_tokens=200,
                          assumptions=EstimateAssumptions(hypothetical_cached_input_tokens=4))
    assert incomplete.status == "partial" and incomplete.total is None
    assert incomplete.subtotal is not None and incomplete.reasons == ("missing_rate:cached_input",)


def test_estimate_inactive_and_activated_prices_are_distinct():
    registry = PricingConfiguration.model_validate({"activations": [activation()]}).build_registry()
    assert estimate().reasons == ("effective_date_unknown",)
    assert estimate(registry=registry, at=START - timedelta(microseconds=1)).total is None
    assert estimate(registry=registry, at=START).total is not None
    assert estimate(registry=registry, at=END).total is None


def test_estimate_timed_history_and_incompatible_terms():
    first = record(native_model=MODEL.provider_model_name, effective_until=START)
    second = record(id="next", native_model=MODEL.provider_model_name, effective_from=START)
    registry = PricingRegistry(records=(first, second))
    assert estimate(registry=registry, at=START - timedelta(seconds=1)).price.record is first
    assert estimate(registry=registry).price.record is second
    request = ProviderRequest(model=MODEL.provider_model_name, prompt="hi")
    result = estimate_cost(MODEL, request, registry=registry, at=START,
                           context=CONTEXT.model_copy(update={"region": "us"}))
    assert result.total is None and result.status == "unresolved"
    assert estimate(registry=PricingRegistry(records=())).reasons == ("unknown_model_price",)


def test_estimate_exact_rates_are_independent_of_ambient_decimal_precision():
    registry = pricing(standard_input="0", standard_output="0.12345678912345678912345678912345")
    snapshot = registry.model_dump_json()
    with localcontext() as ctx:
        ctx.prec = 4
        result = estimate(registry=registry, max_tokens=3)
    assert result.components[0].amount == 0
    assert result.total == Decimal("0.00000037037036737037036737037036737035")
    assert registry.model_dump_json() == snapshot


def test_estimate_never_uses_network(monkeypatch):
    import socket

    def unavailable(*_args, **_kwargs):
        raise AssertionError("No network expected")

    monkeypatch.setattr(socket, "create_connection", unavailable)
    assert estimate(registry=pricing()).status == "estimated"
