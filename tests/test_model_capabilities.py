from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from llm_cost_router.api.app import create_app
from llm_cost_router.models.capabilities import ModelCapabilities, ProviderCapability as Cap, effective_capabilities
from llm_cost_router.models.registry import get_model
from llm_cost_router.models.types import ModelConfig


def test_registry_preserves_alias_and_native_model_id():
    model = get_model("claude-haiku-4-5")
    assert model.id == "claude-haiku-4-5"
    assert model.provider_model_name == "claude-haiku-4-5-20251001"
    assert model.capabilities.state(Cap.CHAT) == "supported"
    assert model.capabilities.state(Cap.TEMPERATURE) == "unsupported"
    assert model.capabilities.state(Cap.VISION) == "unknown"
    assert not ModelCapabilities().supported


@pytest.mark.parametrize("value", [
    {"supported": ["unrecognized"]},
    {"supported": {"chat": True}},
    {"supported": ["chat"], "unsupported": ["chat"]},
    {"supported": ["streaming"]},
    {"ignored_flag": True},
])
def test_model_declarations_are_validated(value):
    with pytest.raises(ValidationError):
        ModelCapabilities.model_validate(value)


@pytest.mark.parametrize("provider", ["anthropic", "unrecognized"])
def test_inconsistent_model_provider_declaration(provider):
    data = get_model("gpt-4o-mini").model_dump()
    with pytest.raises(ValidationError):
        ModelConfig.model_validate(dict(data, provider=provider))


def test_effective_capability_intersection():
    declaration = ModelCapabilities.model_validate({"supported": ["chat", "vision", "tools", "json_mode"]})
    assert effective_capabilities(declaration, {Cap.CHAT, Cap.VISION, Cap.TOOLS, Cap.JSON_MODE, Cap.MAX_TOKENS}) == {
        Cap.CHAT,
    }
    assert effective_capabilities(declaration, {Cap.COMPLETION}) == set()


def test_model_discovery_and_local_validation_protect_provider(monkeypatch):
    app = create_app()
    with TestClient(app) as client:
        upstream = AsyncMock(side_effect=AssertionError("Network must not be called"))
        for provider in app.state.providers.values():
            monkeypatch.setattr(provider, "complete", upstream)
            monkeypatch.setattr(provider, "_get_client", upstream)
        info = {item["id"]: item for item in client.get("/v1/models").json()["models"]}
        haiku = info["claude-haiku-4-5"]
        assert haiku["provider"] == "anthropic" and haiku["quality_tier"] == 2
        assert "completion" in haiku["capabilities"]
        assert not {"tools", "vision", "json_mode", "temperature"} & set(haiku["capabilities"])
        assert haiku["model_capabilities"]["temperature"] == "unsupported"
        assert info["gemini-3-flash"]["model_capabilities"]["streaming"] == "unknown"
        assert client.put("/v1/routing-config", json={
            "routing": dict.fromkeys(("tier_1", "tier_2", "tier_3"), haiku["id"]),
        }).status_code == 200
        response = client.post("/v1/completions", json={"prompt": "hi", "temperature": 0})
        assert response.status_code == 400
        assert response.json()["error_code"] == "UNSUPPORTED_CAPABILITY"
        assert response.json()["trace_id"] == response.headers["x-trace-id"]
        response = client.post("/v1/completions", json={"prompt": "hi", "capabilities": {"temperature": True}})
        assert response.status_code == 422
        upstream.assert_not_called()
