from unittest.mock import patch

import pytest
from pydantic import ValidationError

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.request_features import extract_features
from llm_cost_router.models.capabilities import GATEWAY_CAPABILITIES, ModelCapabilities, ProviderCapability as Cap
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.router.eligibility import evaluate_candidates


def model(alias="example", **overrides):
    return MODEL_REGISTRY["gpt-4o-mini"].model_copy(update={
        "id": alias, "provider_model_name": alias, "context_window_tokens": 8192,
        "context_window_scope": "input_and_output", **overrides,
    })


def candidates(body=None, models=None, adapters=None, **kwargs):
    request = CompletionRequest.model_validate(body or {"prompt": "Respond with JSON."})
    return evaluate_candidates(request, extract_features(request), models if models is not None else {"example": model()},
                               adapters if adapters is not None else {"openai": GATEWAY_CAPABILITIES}, **kwargs)


def codes(issues):
    return {item.code for item in issues}


def test_real_registry_enumeration_and_unknown_context():
    states = candidates(models=MODEL_REGISTRY, adapters=dict.fromkeys(("openai", "anthropic", "gemini"), GATEWAY_CAPABILITIES))
    assert [item.alias for item in states.candidates] == sorted(MODEL_REGISTRY)
    assert all(item.state == "uncertain" and "context_limit_unknown" in codes(item.uncertainty) for item in states.candidates)
    assert all(Cap.JSON_MODE not in row.explicit_capabilities for row in states.candidates)
    assert all(row.readiness == "unknown" for row in states.candidates)


def test_aliases_canonical_identity_and_requested_precedence():
    base = model(model_revision="rollout-1")
    second = model("second")
    registry = {"mirror": base, "example": base, "second": second, "revision": base.model_copy(update={"model_revision": "rev2"})}
    default = candidates(models=registry)
    assert [(x.alias, x.aliases) for x in default.candidates] == [
        ("example", ("example", "mirror")), ("revision", ("revision",)), ("second", ("second",)),
    ]
    explicit = candidates(models=registry, requested_alias="mirror")
    assert explicit.selection == "matched"
    assert [x.state for x in explicit.candidates] == ["eligible", "excluded", "excluded"]
    assert explicit.candidates[0].identity.revision == "rollout-1"
    unknown = candidates(models=registry, requested_alias="unregistered")
    assert unknown.selection == "model_not_configured" and not unknown.candidates
    assert "unregistered" not in unknown.model_dump_json()
    with pytest.raises(ValidationError):
        CompletionRequest.model_validate({"prompt": "test", "model": "unregistered"})


def test_conflicting_alias_and_explicit_disabled():
    original = model()
    result = candidates(models={"example": original, "mirror": original.model_copy(update={"enabled": False})}).candidates[0]
    assert result.state == "uncertain" and "conflicting_alias_configuration" in codes(result.uncertainty)
    disabled = candidates(models={"a": model(enabled=False)}).candidates[0]
    assert disabled.state == "excluded" and codes(disabled.hard_reasons) == {"model_disabled"}


def test_supported_controls_default_separate_and_system_role():
    c = candidates({"messages": [{"role": "system", "content": "Format in JSON."}, {"role": "user", "content": "Hello"}],
                    "stream": True, "temperature": 0, "max_tokens": 25, "stop_sequences": ["done"]}).candidates[0]
    assert c.state == "eligible" and c.default_capabilities == ()
    assert set(c.explicit_capabilities) == {
        Cap.CHAT, Cap.SYSTEM_INSTRUCTION, Cap.STREAMING, Cap.TEMPERATURE, Cap.MAX_TOKENS, Cap.STOP_SEQUENCES,
    }
    vanilla = candidates().candidates[0]
    assert vanilla.default_capabilities == (Cap.MAX_TOKENS,) and vanilla.explicit_capabilities == (Cap.COMPLETION,)


def test_unsupported_unknown_and_adapter_absent_are_distinct():
    caps = ModelCapabilities(supported={Cap.COMPLETION, Cap.MAX_TOKENS}, unsupported={Cap.TEMPERATURE})
    config = {"example": model(capabilities=caps)}
    item = candidates({"prompt": "hey", "temperature": 0}, models=config).candidates[0]
    assert item.state == "ineligible" and codes(item.hard_reasons) == {"model_capability_unsupported"}
    item = candidates({"prompt": "hey", "stream": True}, models=config).candidates[0]
    assert item.state == "uncertain" and codes(item.uncertainty) == {"model_capability_unknown"}
    item = candidates({"prompt": "hey", "stream": True}, adapters={"openai": GATEWAY_CAPABILITIES - {Cap.STREAMING}}).candidates[0]
    assert item.state == "ineligible" and codes(item.hard_reasons) == {"adapter_capability_unsupported"}
    item = candidates(adapters={}).candidates[0]
    assert item.state == "ineligible" and item.readiness == "adapter_missing"


def test_exact_output_cap_vs_input_context_demand_and_missing_cap():
    strong = candidates({"prompt": "hello", "max_tokens": 1025}).candidates[0]
    assert strong.state == "ineligible" and codes(strong.hard_reasons) == {"output_limit_exceeded"}
    pressure = candidates({"prompt": "hello", "system_instruction": "a" * 1200, "max_tokens": 300},
                          models={"example": model(context_window_tokens=500)}).candidates[0]
    assert pressure.state == "uncertain" and codes(pressure.uncertainty) == {"estimated_context_pressure"}
    assert pressure.context.compared_tokens == pressure.context.input_estimate + 300
    input_only = candidates({"prompt": "hello", "max_tokens": 900},
                            models={"example": model(context_window_tokens=20, context_window_scope="input")}).candidates[0]
    assert input_only.state == "eligible" and input_only.context.compared_tokens == input_only.context.input_estimate
    missing = candidates(models={"example": model(max_output_tokens=None)}).candidates[0]
    assert missing.state == "uncertain" and missing.context.state == "estimate_missing"
    no_cap = candidates({"prompt": "hi", "max_tokens": 12},
                        models={"example": model(max_output_tokens=None)}).candidates[0]
    assert "output_limit_unknown" in codes(no_cap.uncertainty)
    with pytest.raises(ValidationError):
        type(model()).model_validate({**model().model_dump(), "context_window_scope": None})


def test_readiness_and_ollama_do_not_change_static_capability_or_use_network():
    models = {"example": model(), "local": model("local", provider="ollama")}
    with patch("socket.socket", side_effect=AssertionError("network")):
        result = candidates({"prompt": "hidden prompt"}, models=models, credentials={"openai": False},
                            adapters=dict.fromkeys(("openai", "ollama"), GATEWAY_CAPABILITIES))
    cloud, local = result.candidates
    assert cloud.state == local.state == "eligible"
    assert cloud.readiness == "configuration_missing" and "provider_configuration_missing" in cloud.readiness_reasons
    assert local.readiness == "unknown" and "local_model_unverified" in local.readiness_reasons
    assert "hidden prompt" not in result.model_dump_json()
