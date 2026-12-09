from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from llm_cost_router.cost.pricing import (
    DEFAULT_PRICING,
    PricingConditions,
    PricingContext,
    PricingRates,
    PricingRecord,
    PricingRegistry,
    PricingResolution,
)
from llm_cost_router.models.registry import get_model

START = datetime(2026, 1, 1, tzinfo=UTC)
NEXT = datetime(2026, 2, 1, tzinfo=UTC)
CONTEXT = PricingContext(
    execution="cloud_api", service_tier="standard", region="global", channel="direct", modality="text", speed="standard",
)


def record(**overrides: object) -> PricingRecord:
    return PricingRecord.model_validate({
        "id": "first", "provider": "openai", "native_model": "gpt-4o", "effective_from": START,
        "conditions": {"service_tier": "standard", "region": "global", "channel": "direct"},
        "rates": {"standard_input": "0.150000000000000000123", "standard_output": "0", "cached_input": None},
        "verification": "operator_configured", "provenance": "Operator fixture contract", **overrides,
    })


def test_exact_decimal_unknown_zero_and_storage_round_trip():
    price = record()
    assert price.rates.standard_input == Decimal("0.150000000000000000123")
    assert price.rates.standard_output == Decimal("0")
    assert price.rates.cached_input is None
    registry = PricingRegistry(records=(price,))
    assert PricingRegistry.model_validate_json(registry.model_dump_json()) == registry
    with pytest.raises(ValidationError, match="frozen_instance"):
        setattr(price.rates, "standard_output", Decimal("1"))


@pytest.mark.parametrize("rate", [-1, "-1", True, 0.15, "NaN", "Infinity", "-Infinity", float("nan")])
def test_reject_invalid_rates(rate):
    with pytest.raises(ValidationError):
        PricingRates.model_validate({"cached_input": rate})


@pytest.mark.parametrize("overrides", [
    {"currency": "EUR"}, {"unit": "per_token"}, {"id": " "}, {"provenance": ""},
    {"effective_from": datetime(2026, 1, 1)}, {"effective_until": START},
    {"effective_from": None, "effective_until": NEXT},
    {"verification": "documented"}, {"verification": "legacy_unverified"},
])
def test_validate_price_records(overrides):
    with pytest.raises(ValidationError):
        record(**overrides)


def test_history_resolution_boundaries_and_alias_compatibility():
    first = record(effective_until=NEXT)
    second = record(id="second", effective_from=NEXT)
    registry = PricingRegistry(records=(second, first))
    for time, expected in [(START, first), (NEXT - timedelta(microseconds=1), first), (NEXT, second)]:
        assert registry.resolve_alias("gpt-4o", context=CONTEXT, at=time).record is expected
    assert registry.resolve_alias(
        "gpt-4o", context=CONTEXT, at=NEXT.astimezone(timezone(timedelta(hours=5, minutes=30))),
    ).record is second
    assert registry.resolve_alias(
        "gpt-4o", context=CONTEXT, at=START - timedelta(microseconds=1),
    ) == PricingResolution("outside_effective_interval")
    with pytest.raises(ValueError, match="timezone-aware"):
        registry.resolve_alias("gpt-4o", at=START.replace(tzinfo=None), context=CONTEXT)


@pytest.mark.parametrize("identity", [
    ("anthropic", "gpt-4o", None), ("openai", "GPT-4o", None), ("openai", "gpt-4o-2024-08-06", None),
    ("openai", "gpt-4o", "2024-08-06"),
])
def test_exact_provider_identity_and_revision(identity):
    provider, model, revision = identity
    registry = PricingRegistry(records=(record(),))
    assert registry.resolve(provider, model, revision=revision, at=START, context=CONTEXT) == PricingResolution(
        "unknown_model_price",
    )


def conditions(**overrides: object) -> PricingConditions:
    return PricingConditions.model_validate({
        "service_tier": "standard", "region": "global", "channel": "direct", **overrides,
    })


def test_resolve_only_matching_service_region_size_channel_and_modality():
    first = record(conditions=conditions(max_prompt_tokens_exclusive=100))
    second = record(id="large", conditions=conditions(min_prompt_tokens=100))
    priority = record(id="priority", conditions=conditions(service_tier="priority"))
    registry = PricingRegistry(records=(first, second, priority))
    for facts, expected in [
        ({"prompt_tokens": 99}, first), ({"prompt_tokens": 100}, second), ({"service_tier": "priority"}, priority),
    ]:
        context = CONTEXT.model_copy(update=facts)
        assert registry.resolve_alias("gpt-4o", at=START, context=context).record is expected
    for facts in [{}, {"region": "us"}, {"channel": "partner"}, {"modality": "audio"}, {"service_tier": None}]:
        assert registry.resolve_alias(
            "gpt-4o", at=START, context=CONTEXT.model_copy(update=facts),
        ) == PricingResolution("conditions_unresolved")


def test_overlap_and_invalid_prompt_ranges():
    with pytest.raises(ValidationError, match="Overlapping"):
        PricingRegistry(records=(record(), record(id="overlap", effective_from=NEXT)))
    with pytest.raises(ValidationError, match="Overlapping"):
        PricingRegistry(records=(
            record(conditions=conditions(max_prompt_tokens_exclusive=101)),
            record(id="overlap", conditions=conditions(min_prompt_tokens=100)),
        ))
    with pytest.raises(ValidationError, match="Duplicate"):
        PricingRegistry(records=(record(), record(effective_from=None)))
    with pytest.raises(ValidationError, match="nonempty"):
        conditions(min_prompt_tokens=100, max_prompt_tokens_exclusive=100)


def test_installed_observations_cannot_be_used_for_historical_resolution():
    current = {price.native_model: price for price in DEFAULT_PRICING.records}
    verified = current["claude-sonnet-5"]
    assert verified.rates.cache_write_5m == Decimal("2.50")
    assert verified.rates.cache_write_1h == Decimal("4")
    assert verified.rates.standard_output == Decimal("10")
    assert get_model("claude-sonnet-5").cost_per_output_token == 15 / 1_000_000
    assert verified.verification == "documented" and verified.observed_on == date(2026, 12, 3)
    assert verified.provenance.startswith("https://platform.claude.com/")
    assert current["gemini-3-flash"].verification == "legacy_unverified"
    assert DEFAULT_PRICING.resolve_alias("claude-sonnet-5", at=START, context=CONTEXT) == PricingResolution(
        "effective_date_unknown",
    )
    assert DEFAULT_PRICING.resolve_alias("gemini-3-flash", at=NEXT, context=CONTEXT) == PricingResolution(
        "legacy_unverified",
    )
    assert "gemini-3-flash-preview" not in current


def test_ollama_local_classification_requires_operator_confirmation():
    for context, expected in [
        (PricingContext(), "conditions_unresolved"),
        (CONTEXT, "unknown_model_price"),
        (PricingContext(execution="operator_confirmed_local"), "local_no_api_charge"),
    ]:
        assert DEFAULT_PRICING.resolve("ollama", "local-model", at=START, context=context) == PricingResolution(expected)
