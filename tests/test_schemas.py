"""Comprehensive test suite for Pydantic v2 schemas (Task T013).

Covers all 14 required areas:
1. Valid request payloads.
2. Missing required fields.
3. Invalid field types.
4. Field length and numeric constraints.
5. Optional and nullable values.
6. Default values.
7. Nested model validation.
8. Invalid enum or constrained values.
9. Response serialization.
10. Response-model validation.
11. Existing API contract compatibility.
12. T012 validation-error sanitization.
13. Sensitive input non-disclosure.
14. Existing successful endpoint behavior.
"""

from unittest.mock import patch
import pytest
from pydantic import ValidationError
from fastapi.testclient import TestClient

from llm_cost_router.api.app import create_app
from llm_cost_router.providers.interface import ProviderResponse, TokenUsage
from llm_cost_router.api.schemas import (
    CompletionRequest,
    CompletionResponse,
    ModelInfo,
    ModelsResponse,
    RoutingConfig,
    Stats,
    StatsResponse,
)
from llm_cost_router.models.types import Response, Tier
from llm_cost_router.storage.stats import DailyStat
from llm_cost_router.api.errors import ProblemDetails

pytestmark = [pytest.mark.unit]


# ==============================================================================
# 1. CompletionRequest Validation Tests
# ==============================================================================


def test_completion_request_valid_payloads() -> None:
    """Requirement 1: Valid request payloads pass validation and preserve content."""
    req1 = CompletionRequest(prompt="What is the capital of France?")
    assert req1.prompt == "What is the capital of France?"

    # Unicode / multilingual prompt
    req2 = CompletionRequest(prompt="こんにちは世界！ ¿Cómo estás? 🚀")
    assert req2.prompt == "こんにちは世界！ ¿Cómo estás? 🚀"

    # Multi-line prompt
    req3 = CompletionRequest(prompt="Line 1\nLine 2\nLine 3")
    assert req3.prompt == "Line 1\nLine 2\nLine 3"


def test_completion_request_missing_required_fields() -> None:
    """Requirement 2: Missing both prompt and messages raises ValidationError."""
    with pytest.raises(ValidationError) as exc_info:
        CompletionRequest.model_validate({})

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ()
    assert "either a prompt or messages" in errors[0]["msg"]


def test_completion_request_invalid_field_types() -> None:
    """Requirement 3: Invalid field types raise ValidationError."""
    with pytest.raises(ValidationError) as exc_info1:
        CompletionRequest.model_validate({"prompt": 12345})
    assert exc_info1.value.errors()[0]["type"] == "string_type"

    with pytest.raises(ValidationError) as exc_info2:
        CompletionRequest.model_validate({"prompt": ["hello", "world"]})
    assert exc_info2.value.errors()[0]["type"] == "string_type"

    with pytest.raises(ValidationError) as exc_info3:
        CompletionRequest.model_validate({"prompt": None})
    assert exc_info3.value.errors()[0]["type"] == "value_error"


def test_completion_request_field_length_and_blank_constraints() -> None:
    """Requirement 4: Length constraints and blank prompt rejection."""
    # Empty string fails min_length=1
    with pytest.raises(ValidationError) as exc_empty:
        CompletionRequest.model_validate({"prompt": ""})
    assert exc_empty.value.errors()[0]["type"] == "string_too_short"

    # Whitespace-only string fails blank check validator
    with pytest.raises(ValidationError) as exc_blank:
        CompletionRequest.model_validate({"prompt": "     \t\n  "})
    assert exc_blank.value.errors()[0]["type"] == "value_error"
    assert "blank" in str(exc_blank.value)

    # Prompt exceeding 100,000 characters
    long_prompt = "a" * 100_001
    with pytest.raises(ValidationError) as exc_long:
        CompletionRequest.model_validate({"prompt": long_prompt})
    assert exc_long.value.errors()[0]["type"] == "string_too_long"

    # Exactly 100,000 characters is accepted
    max_prompt = "a" * 100_000
    req_max = CompletionRequest.model_validate({"prompt": max_prompt})
    assert len(req_max.prompt) == 100_000


def test_completion_request_extra_fields_forbidden() -> None:
    """Requirement 8: Extra fields are strictly forbidden on CompletionRequest."""
    with pytest.raises(ValidationError) as exc_extra:
        CompletionRequest.model_validate({"prompt": "valid prompt", "extra_param": "forbidden"})
    assert exc_extra.value.errors()[0]["type"] == "extra_forbidden"


# ==============================================================================
# 2. CompletionResponse Validation Tests
# ==============================================================================


def test_completion_response_valid() -> None:
    """Requirement 1 & 10: CompletionResponse validates and serializes correctly."""
    resp = CompletionResponse(
        output="Paris",
        model_used="gpt-4o-mini",
        tier=1,
        reason="Heuristic routed based on prompt length",
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.000015,
        latency_ms=120.5,
    )
    assert resp.output == "Paris"
    assert resp.model_used == "gpt-4o-mini"
    assert resp.tier == 1
    assert resp.input_tokens == 10
    assert resp.cost_usd == 0.000015


def test_completion_response_numeric_constraints() -> None:
    """Requirement 4: Numeric bounds on CompletionResponse fields."""
    # Tier out of bounds (< 1)
    with pytest.raises(ValidationError) as exc1:
        CompletionResponse(
            output="test",
            model_used="model",
            tier=0,
            reason="reason",
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            latency_ms=0.0,
        )
    assert exc1.value.errors()[0]["loc"] == ("tier",)

    # Tier out of bounds (> 3)
    with pytest.raises(ValidationError) as exc2:
        CompletionResponse(
            output="test",
            model_used="model",
            tier=4,
            reason="reason",
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            latency_ms=0.0,
        )
    assert exc2.value.errors()[0]["loc"] == ("tier",)

    # Negative tokens
    with pytest.raises(ValidationError) as exc3:
        CompletionResponse(
            output="test",
            model_used="model",
            tier=1,
            reason="reason",
            input_tokens=-1,
            output_tokens=0,
            cost_usd=0.0,
            latency_ms=0.0,
        )
    assert exc3.value.errors()[0]["loc"] == ("input_tokens",)

    # Negative cost
    with pytest.raises(ValidationError) as exc4:
        CompletionResponse(
            output="test",
            model_used="model",
            tier=1,
            reason="reason",
            input_tokens=0,
            output_tokens=0,
            cost_usd=-0.001,
            latency_ms=0.0,
        )
    assert exc4.value.errors()[0]["loc"] == ("cost_usd",)


# ==============================================================================
# 3. ModelInfo & ModelsResponse Tests
# ==============================================================================


def test_model_info_validation_and_constraints() -> None:
    """Requirement 1 & 4: ModelInfo field validation and bounds."""
    info = ModelInfo(
        id="gpt-4o-mini",
        provider="openai",
        cost_per_input_token=0.00000015,
        cost_per_output_token=0.0000006,
        quality_tier=1,
    )
    assert info.id == "gpt-4o-mini"
    assert info.quality_tier == 1

    # Invalid quality tier (< 1)
    with pytest.raises(ValidationError):
        ModelInfo(
            id="test",
            provider="test",
            cost_per_input_token=0.0,
            cost_per_output_token=0.0,
            quality_tier=0,
        )

    # Empty string ID rejected
    with pytest.raises(ValidationError):
        ModelInfo(
            id="",
            provider="test",
            cost_per_input_token=0.0,
            cost_per_output_token=0.0,
            quality_tier=1,
        )

    # Negative cost rejected
    with pytest.raises(ValidationError):
        ModelInfo(
            id="test",
            provider="test",
            cost_per_input_token=-0.01,
            cost_per_output_token=0.0,
            quality_tier=1,
        )


def test_models_response_default_factory_and_serialization() -> None:
    """Requirement 6 & 9: ModelsResponse handles defaults and list serialization."""
    # Empty models list default
    resp_empty = ModelsResponse()
    assert resp_empty.models == []

    # Non-empty list
    item = ModelInfo(
        id="claude-sonnet-5",
        provider="anthropic",
        cost_per_input_token=0.000003,
        cost_per_output_token=0.000015,
        quality_tier=3,
    )
    resp = ModelsResponse(models=[item])
    assert len(resp.models) == 1
    dump = resp.model_dump()
    assert dump["models"][0]["id"] == "claude-sonnet-5"
    assert dump["models"][0]["quality_tier"] == 3


# ==============================================================================
# 4. RoutingConfig Schema Tests
# ==============================================================================


def test_routing_config_validation_and_model_resolution() -> None:
    """Requirement 1 & 7: RoutingConfig validates all tier keys and resolves model IDs."""
    config_data = {
        "routing": {
            "tier_1": "gpt-4o-mini",
            "tier_2": "gemini-3-flash",
            "tier_3": "claude-sonnet-5",
        }
    }
    config = RoutingConfig.model_validate(config_data)
    assert config.model_id_for(Tier.TIER_1) == "gpt-4o-mini"
    assert config.model_id_for(Tier.TIER_2) == "gemini-3-flash"
    assert config.model_id_for(Tier.TIER_3) == "claude-sonnet-5"


def test_routing_config_missing_and_unknown_keys() -> None:
    """Requirement 2 & 8: RoutingConfig rejects missing or unknown tier keys."""
    # Missing tier_3
    with pytest.raises(ValidationError) as exc1:
        RoutingConfig.model_validate({"routing": {"tier_1": "gpt-4o-mini", "tier_2": "gemini-3-flash"}})
    assert "missing tier keys" in str(exc1.value)

    # Unknown tier_4
    with pytest.raises(ValidationError) as exc2:
        RoutingConfig.model_validate(
            {
                "routing": {
                    "tier_1": "gpt-4o-mini",
                    "tier_2": "gemini-3-flash",
                    "tier_3": "claude-sonnet-5",
                    "tier_4": "extra",
                }
            }
        )
    assert "unknown tier keys" in str(exc2.value)


def test_routing_config_empty_model_id_and_extra_forbidden() -> None:
    """Requirement 4 & 8: Empty model ID strings and root extra fields are rejected."""
    # Empty model ID string inside routing
    with pytest.raises(ValidationError) as exc_empty:
        RoutingConfig.model_validate(
            {
                "routing": {
                    "tier_1": "   ",
                    "tier_2": "gemini-3-flash",
                    "tier_3": "claude-sonnet-5",
                }
            }
        )
    assert "non-empty model ID string" in str(exc_empty.value)

    # Extra root fields forbidden
    with pytest.raises(ValidationError) as exc_extra:
        RoutingConfig.model_validate(
            {
                "routing": {
                    "tier_1": "gpt-4o-mini",
                    "tier_2": "gemini-3-flash",
                    "tier_3": "claude-sonnet-5",
                },
                "unauthorized_field": "injected",
            }
        )
    assert exc_extra.value.errors()[0]["type"] == "extra_forbidden"


# ==============================================================================
# 5. Stats and DailyStat Schemas Tests
# ==============================================================================


def test_stats_schema_validation_and_defaults() -> None:
    """Requirement 5 & 6: Stats schema default values and non-negative constraints."""
    stats = Stats()
    assert stats.total_requests == 0
    assert stats.total_cost_usd == 0.0
    assert stats.cost_by_tier == {}
    assert stats.cost_by_model == {}
    assert stats.baseline_cost_usd == 0.0
    assert stats.savings_usd == 0.0
    assert stats.savings_pct == 0.0

    # Negative total_requests rejected
    with pytest.raises(ValidationError):
        Stats(total_requests=-1)

    # Negative total_cost_usd rejected
    with pytest.raises(ValidationError):
        Stats(total_cost_usd=-0.01)


def test_daily_stat_schema_validation_and_date_pattern() -> None:
    """Requirement 4 & 8: DailyStat date pattern and escalation_rate constraints."""
    day = DailyStat(
        date="2026-11-07",
        cost_usd=0.125,
        baseline_usd=0.450,
        requests=10,
        escalations=2,
        escalation_rate=0.2,
    )
    assert day.date == "2026-11-07"
    assert day.escalation_rate == 0.2

    # Malformed date string rejected
    with pytest.raises(ValidationError):
        DailyStat(date="11-07-2026", cost_usd=0.0, baseline_usd=0.0, requests=0, escalations=0, escalation_rate=0.0)

    # Escalation rate > 1.0 rejected
    with pytest.raises(ValidationError):
        DailyStat(date="2026-11-07", cost_usd=0.0, baseline_usd=0.0, requests=0, escalations=0, escalation_rate=1.5)


def test_daily_stat_calendar_date_validation() -> None:
    """T013-C1: Comprehensive calendar-date validation (valid, invalid month/day, leap-year checks)."""
    # 1. Valid date
    stat_valid = DailyStat(date="2026-11-07")
    assert stat_valid.date == "2026-11-07"

    # 2. Invalid month (> 12)
    with pytest.raises(ValidationError) as exc_m1:
        DailyStat(date="2026-13-01")
    assert "Invalid calendar date" in str(exc_m1.value)

    # Invalid month (00)
    with pytest.raises(ValidationError) as exc_m2:
        DailyStat(date="2026-00-15")
    assert "Invalid calendar date" in str(exc_m2.value)

    # 3. Invalid day for month (April has 30 days, 31 is invalid)
    with pytest.raises(ValidationError) as exc_d1:
        DailyStat(date="2026-04-31")
    assert "Invalid calendar date" in str(exc_d1.value)

    # Invalid day (32)
    with pytest.raises(ValidationError) as exc_d2:
        DailyStat(date="2026-01-32")
    assert "Invalid calendar date" in str(exc_d2.value)

    # 4. Leap-year date (2024 is a leap year -> Feb 29 is valid)
    stat_leap = DailyStat(date="2024-02-29")
    assert stat_leap.date == "2024-02-29"

    # Century leap year (2000 is a leap year -> Feb 29 is valid)
    stat_century = DailyStat(date="2000-02-29")
    assert stat_century.date == "2000-02-29"

    # 5. Invalid leap-year date (2023 is not a leap year -> Feb 29 is invalid)
    with pytest.raises(ValidationError) as exc_leap1:
        DailyStat(date="2023-02-29")
    assert "Invalid calendar date" in str(exc_leap1.value)

    # Invalid leap-year date (2025 is not a leap year -> Feb 29 is invalid)
    with pytest.raises(ValidationError) as exc_leap2:
        DailyStat(date="2025-02-29")
    assert "Invalid calendar date" in str(exc_leap2.value)

    # Century non-leap year (1900 is not a leap year -> Feb 29 is invalid)
    with pytest.raises(ValidationError) as exc_century:
        DailyStat(date="1900-02-29")
    assert "Invalid calendar date" in str(exc_century.value)


# ==============================================================================
# 6. ProblemDetails Schema Tests
# ==============================================================================


def test_problem_details_schema() -> None:
    """Requirement 1, 9, 10: ProblemDetails RFC 7807 serialization and field constraints."""
    problem = ProblemDetails(
        type="https://llm-cost-autopilot/errors/validation-error",
        title="Validation Error",
        status=422,
        detail="Request payload validation failed.",
        instance="/v1/completions",
        error_code="VALIDATION_ERROR",
        errors=[{"field": "prompt", "message": "Field required.", "type": "missing"}],
    )
    dump = problem.model_dump()
    assert dump["status"] == 422
    assert dump["error_code"] == "VALIDATION_ERROR"
    assert dump["errors"][0]["field"] == "prompt"


# ==============================================================================
# 7. Endpoint Integration & Backward Compatibility Tests
# ==============================================================================


def _fake_completion(model_id: str = "gpt-4o-mini", provider: str = "openai", text: str = "Paris"):
    return ProviderResponse(
        provider=provider, model=model_id, content=text, finish_reason="stop",
        usage=TokenUsage(input_tokens=5, output_tokens=1, input_tokens_total=5, total_tokens=6,
                         total_source="reported", raw_usage={"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}),
        latency_ms=42.0, metadata={"outcome": "completed"},
    )


def _fake_response(model_id: str = "gpt-4o-mini", provider: str = "openai", text: str = "Paris") -> Response:
    return Response(
        output_text=text,
        model_id=model_id,
        provider=provider,
        input_tokens=5,
        output_tokens=1,
        cost_usd=0.000002,
        latency_ms=42.0,
    )


def test_endpoint_completions_successful_contract() -> None:
    """Requirement 11 & 14: Existing successful completion behavior and contract preserved."""
    app = create_app()
    with patch("llm_cost_router.api.routes.dispatch_completion", return_value=_fake_completion()):
        with patch(
            "llm_cost_router.verification.verifier.send_request",
            return_value=_fake_response(text="5"),
        ):
            with TestClient(app) as client:
                resp = client.post(
                    "/v1/completions",
                    json={"prompt": "What is the capital of France?"},
                )

    assert resp.status_code == 200
    body = resp.json()
    # Verified against CompletionResponse schema
    validated = CompletionResponse.model_validate(body)
    assert validated.output == "Paris"
    assert validated.model_used == "gpt-4o-mini"
    assert validated.tier == 1


def test_endpoint_completions_whitespace_prompt_rejected() -> None:
    """Requirement 4 & 12: Whitespace-only prompt is rejected with 422 Problem Details."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post("/v1/completions", json={"prompt": "    \t   "})

    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "VALIDATION_ERROR"
    assert body["errors"][0]["field"] == "prompt"
    assert "Invalid value provided" in body["errors"][0]["message"]


def test_endpoint_completions_extra_fields_rejected() -> None:
    """Requirement 8 & 12: Extra fields sent to completions are rejected with 422."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/v1/completions",
            json={"prompt": "Valid prompt", "unauthorized_injected_key": "val"},
        )

    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "VALIDATION_ERROR"
    # Extra forbidden field is mapped safely to "payload" per T012 security boundary
    assert body["errors"][0]["field"] == "payload"


def test_endpoint_models_response_contract() -> None:
    """Requirement 11 & 14: GET /v1/models response matches ModelsResponse schema."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/v1/models")

    assert resp.status_code == 200
    body = resp.json()
    validated = ModelsResponse.model_validate(body)
    assert len(validated.models) >= 3
    ids = {m.id for m in validated.models}
    assert "gpt-4o-mini" in ids
    assert "claude-sonnet-5" in ids
    assert "gemini-3-flash" in ids


def test_endpoint_stats_response_contract() -> None:
    """Requirement 11 & 14: GET /v1/stats response matches Stats schema."""
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/v1/stats")

    assert resp.status_code == 200
    body = resp.json()
    validated = StatsResponse.model_validate(body)
    assert validated.total_requests >= 0
    assert validated.total_cost_usd >= 0.0


def test_endpoint_routing_config_put_and_validation() -> None:
    """Requirement 11, 12, 14: PUT /v1/routing-config succeeds with valid config and fails with invalid."""
    app = create_app()
    new_routing = {
        "routing": {
            "tier_1": "claude-haiku-4-5",
            "tier_2": "gemini-3-flash",
            "tier_3": "claude-sonnet-5",
        }
    }
    with patch(
        "llm_cost_router.api.routes.dispatch_completion",
        return_value=_fake_completion(model_id="claude-haiku-4-5", provider="anthropic"),
    ):
        with patch(
            "llm_cost_router.verification.verifier.send_request",
            return_value=_fake_response(text="5"),
        ):
            with TestClient(app) as client:
                put_resp = client.put("/v1/routing-config", json=new_routing)
                assert put_resp.status_code == 200
                validated = RoutingConfig.model_validate(put_resp.json())
                assert validated.model_id_for(Tier.TIER_1) == "claude-haiku-4-5"

                # Reject extra root field
                bad_put = client.put(
                    "/v1/routing-config",
                    json={
                        "routing": {
                            "tier_1": "claude-haiku-4-5",
                            "tier_2": "gemini-3-flash",
                            "tier_3": "claude-sonnet-5",
                        },
                        "extra_key": "forbidden",
                    },
                )
                assert bad_put.status_code == 422
                assert bad_put.json()["errors"][0]["field"] == "payload"


# ==============================================================================
# 8. T012 Error Sanitization & Non-Disclosure Tests
# ==============================================================================


def test_sensitive_input_non_disclosure_in_schema_validation() -> None:
    """Requirement 12 & 13: Sensitive input in prompt or extra fields is never reflected in validation errors."""
    app = create_app()
    sensitive_token = "sk-proj-CONFIDENTIAL_AUTH_KEY_THAT_MUST_NOT_BE_LEAKED_998877"

    with TestClient(app) as client:
        # Sensitive value in prompt exceeding length
        resp1 = client.post(
            "/v1/completions",
            json={"prompt": sensitive_token + "a" * 100_000},
        )
        assert resp1.status_code == 422
        assert sensitive_token not in resp1.text

        # Sensitive value in extra key name
        resp2 = client.post(
            "/v1/completions",
            json={"prompt": "valid prompt", sensitive_token: "value"},
        )
        assert resp2.status_code == 422
        assert sensitive_token not in resp2.text
        assert resp2.json()["errors"][0]["field"] == "payload"
