from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from llm_cost_router.cost.activation import PricingConfiguration, load_pricing
from llm_cost_router.cost.pricing import DEFAULT_PRICING, PricingContext


APPROVAL = datetime(2026, 12, 4, tzinfo=UTC)
START = APPROVAL + timedelta(days=1)
END = START + timedelta(days=1)
OBSERVATION = "openai-gpt-4o-mini-observed-2026-12-03"
CONTEXT = PricingContext(
    execution="cloud_api", service_tier="standard", channel="direct", region="global", modality="text", speed="standard",
)


def activation(**overrides):
    return dict(observation_id=OBSERVATION, record_id="app-v1", approved_at=APPROVAL,
                effective_from=START, effective_until=END) | overrides


def test_activation_is_prospective_and_provenance_is_preserved():
    config = PricingConfiguration.model_validate({"activations": [activation()]})
    registry = config.build_registry()
    price = registry.resolve_alias("gpt-4o-mini", at=START, context=CONTEXT).record
    assert price is not None
    source = next(record for record in DEFAULT_PRICING.records if record.id == OBSERVATION)
    assert price.id == "app-v1" and price.observation_id == source.id
    assert (price.identity, price.rates, price.conditions) == (source.identity, source.rates, source.conditions)
    assert (price.provenance, price.observed_on) == (source.provenance, source.observed_on)
    assert price.verification == "operator_configured" and price.application_approved_at == APPROVAL
    for instant in [START - timedelta(microseconds=1), END]:
        assert registry.resolve_alias("gpt-4o-mini", at=instant, context=CONTEXT).record is None
    assert registry.resolve("openai", "gpt-4o-mini-2024-07-18", at=START, context=CONTEXT).record is None
    assert registry.resolve_alias("gpt-4o-mini", at=START, context=CONTEXT.model_copy(update={"region": "us"})).record is None
    assert DEFAULT_PRICING.resolve_alias("gpt-4o-mini", at=START, context=CONTEXT).status == "effective_date_unknown"


@pytest.mark.parametrize("updates", [
    {"observation_id": "gemini-3-flash-legacy-configured"},
    {"observation_id": "missing"},
    {"effective_from": datetime(2026, 12, 2, tzinfo=UTC)},
    {"effective_until": START},
    {"approved_at": datetime(2026, 12, 2, tzinfo=UTC)},
    {"approved_at": datetime(2026, 12, 2)},
    {"record_id": OBSERVATION},
    {"conditions": {"service_tier": "priority"}},
    {"rates": {"standard_input": "0"}},
])
def test_activation_rejects_invalid_or_incompatible_updates(updates):
    with pytest.raises(ValueError):
        PricingConfiguration.model_validate({"activations": [activation(**updates)]}).build_registry()


def test_activation_rejects_overlapping_application_versions():
    config = PricingConfiguration.model_validate({"activations": [activation(), activation(record_id="app-v2")]})
    with pytest.raises(ValidationError, match="Overlapping"):
        config.build_registry()


def test_activation_loads_trusted_file_without_changing_default(tmp_path):
    path = tmp_path / "pricing.json"
    config = PricingConfiguration.model_validate({
        "activations": [activation()],
        "executions": [{"provider": "openai", "native_model": "gpt-4o-mini", "context": CONTEXT}],
    })
    path.write_text(config.model_dump_json(), encoding="utf8")
    loaded, registry = load_pricing(path)
    assert loaded.context_for("openai", "gpt-4o-mini") == CONTEXT
    assert loaded.context_for("ollama", "local:latest").execution is None
    assert registry.resolve_alias("gpt-4o-mini", at=START, context=CONTEXT).record is not None
    assert load_pricing(None)[1] is DEFAULT_PRICING
    path.write_text('{"secrets":"private or malformed"}', encoding="utf8")
    with pytest.raises(ValueError, match="^Invalid operator pricing configuration\\.$") as caught:
        load_pricing(path)
    assert caught.value.__suppress_context__


@pytest.mark.parametrize(("provider", "context"), [
    ("openai", PricingContext(execution="operator_confirmed_local")),
    ("openai", CONTEXT.model_copy(update={"service_tier": None})),
    ("ollama", CONTEXT.model_copy(update={"channel": "partner"})),
    ("openai", CONTEXT.model_copy(update={"prompt_tokens": 50})),
])
def test_activation_requires_explicit_compatible_execution_facts(provider, context):
    with pytest.raises(ValidationError):
        PricingConfiguration.model_validate({
            "executions": [{"provider": provider, "native_model": "name", "context": context}],
        })


def test_activation_explicit_record_requires_operator_approval():
    source = DEFAULT_PRICING.records[0]
    record = {**source.model_dump(), "id": "custom", "verification": "operator_configured",
              "native_model": "exact-model", "effective_from": START, "application_approved_at": APPROVAL,
              "observed_on": None, "provenance": "operator test evidence"}
    config = PricingConfiguration.model_validate({"records": [record]})
    assert config.build_registry().resolve("openai", "exact-model", at=START, context=CONTEXT).record is not None
    record.pop("application_approved_at")
    with pytest.raises(ValidationError):
        PricingConfiguration.model_validate({"records": [record]})
