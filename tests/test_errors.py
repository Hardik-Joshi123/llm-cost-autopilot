"""Comprehensive tests for Custom Exception & Error Handling Framework (T012 & T012-C1)."""

import io
import json
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, field_validator
import pytest

from llm_cost_router.api.app import create_app
from llm_cost_router.api.errors import (
    PROBLEM_JSON_MEDIA_TYPE,
    create_problem_response,
)
from llm_cost_router.core.exceptions import (
    ApplicationError,
    ConfigurationError,
    DatabaseConnectionError,
    DatabaseQueryError,
    InvalidRoutingConfigError,
    ModelNotFoundError,
    ModelUnavailableError,
    NoViableRouteError,
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    ResourceNotFoundError,
    RoutingError,
    StorageError,
    UnsupportedProviderError,
    ValidationAppError,
)
from llm_cost_router.models.types import (
    ProviderRequestError as TypesProviderRequestError,
    Response,
    UnsupportedProviderError as TypesUnsupportedProviderError,
)
from llm_cost_router.observability import setup_logging
from llm_cost_router.settings import Settings
from llm_cost_router.storage.db import get_connection, init_db
from llm_cost_router.storage.request_log import log_request
from llm_cost_router.verification.verifier import verify_response

pytestmark = [pytest.mark.unit]


# ==============================================================================
# 1. Exception Hierarchy & Inheritance Tests
# ==============================================================================


def test_exception_hierarchy_inheritance() -> None:
    """Verify that domain exceptions correctly inherit from ApplicationError and standard types."""
    # Root
    assert issubclass(ApplicationError, Exception)

    # Configuration & Validation
    assert issubclass(ConfigurationError, ApplicationError)
    assert issubclass(ValidationAppError, ApplicationError)

    # Resource & Model
    assert issubclass(ResourceNotFoundError, ApplicationError)
    assert issubclass(ModelNotFoundError, ResourceNotFoundError)
    assert issubclass(ModelNotFoundError, KeyError)

    # Routing
    assert issubclass(RoutingError, ApplicationError)
    assert issubclass(InvalidRoutingConfigError, RoutingError)
    assert issubclass(InvalidRoutingConfigError, ValueError)
    assert issubclass(ModelUnavailableError, RoutingError)
    assert issubclass(NoViableRouteError, RoutingError)

    # Provider
    assert issubclass(ProviderError, ApplicationError)
    assert issubclass(ProviderRequestError, ProviderError)
    assert issubclass(UnsupportedProviderError, ProviderError)
    assert issubclass(ProviderAuthenticationError, ProviderError)
    assert issubclass(ProviderRateLimitError, ProviderError)
    assert issubclass(ProviderTimeoutError, ProviderError)
    assert issubclass(ProviderUnavailableError, ProviderError)

    # Storage
    assert issubclass(StorageError, ApplicationError)
    assert issubclass(DatabaseConnectionError, StorageError)
    assert issubclass(DatabaseQueryError, StorageError)


def test_provider_request_error_backward_compatibility() -> None:
    """Verify that ProviderRequestError re-exported from models.types is identical and compatible."""
    assert TypesProviderRequestError is ProviderRequestError
    assert TypesUnsupportedProviderError is UnsupportedProviderError

    err = ProviderRequestError("Test failure")
    assert isinstance(err, Exception)
    assert isinstance(err, ApplicationError)
    assert isinstance(err, ProviderError)
    assert isinstance(err, TypesProviderRequestError)


def test_exception_status_and_defaults() -> None:
    """Verify default HTTP status codes and error codes across the hierarchy."""
    assert ApplicationError("test").http_status == 500
    assert ConfigurationError("test").http_status == 500
    assert ValidationAppError("test").http_status == 422
    assert ResourceNotFoundError("test").http_status == 404
    assert ModelNotFoundError("test").http_status == 404
    assert InvalidRoutingConfigError("test").http_status == 422
    assert ModelUnavailableError("test").http_status == 503
    assert NoViableRouteError("test").http_status == 500
    assert ProviderError("test").http_status == 502
    assert ProviderRequestError("test").http_status == 502
    assert UnsupportedProviderError("test").http_status == 502
    assert ProviderAuthenticationError("test").http_status == 502
    assert ProviderRateLimitError("test").http_status == 429
    assert ProviderTimeoutError("test").http_status == 504
    assert ProviderUnavailableError("test").http_status == 503
    assert StorageError("test").http_status == 500


def test_exception_chaining_and_context() -> None:
    """Verify exception chaining with __cause__ and internal diagnostic context."""
    original_cause = RuntimeError("Low-level connection timeout")
    ctx = {"provider": "openai", "model": "gpt-4o", "attempt": 3}
    app_err = ProviderTimeoutError(
        "OpenAI connection timed out after 30s",
        context=ctx,
    )
    app_err.__cause__ = original_cause

    assert app_err.__cause__ is original_cause
    assert app_err.context == ctx
    assert app_err.http_status == 504
    assert app_err.error_code == "PROVIDER_TIMEOUT"


# ==============================================================================
# 2. RFC 7807 Response Construction Tests
# ==============================================================================


def test_create_problem_response_format() -> None:
    """Verify that create_problem_response produces RFC 7807 compliant JSONResponse."""
    resp = create_problem_response(
        status=503,
        title="Service Unavailable",
        detail="Provider is down for maintenance.",
        instance="/v1/completions",
        error_code="PROVIDER_UNAVAILABLE",
        headers={"Retry-After": "60"},
    )

    assert resp.status_code == 503
    assert resp.media_type == PROBLEM_JSON_MEDIA_TYPE
    assert resp.headers["content-type"] == PROBLEM_JSON_MEDIA_TYPE
    assert resp.headers["retry-after"] == "60"

    body = json.loads(resp.body.decode("utf-8"))
    assert body["type"] == "https://llm-cost-autopilot/errors/provider-unavailable"
    assert body["title"] == "Service Unavailable"
    assert body["status"] == 503
    assert body["detail"] == "Provider is down for maintenance."
    assert body["instance"] == "/v1/completions"
    assert body["error_code"] == "PROVIDER_UNAVAILABLE"


def test_to_problem_details_method() -> None:
    """Verify ApplicationError.to_problem_details dictionary generation with safe defaults."""
    err = ModelUnavailableError("Claude 3.5 Sonnet is currently at capacity.")
    details = err.to_problem_details(instance="/v1/completions")

    assert details["status"] == 503
    assert details["error_code"] == "MODEL_UNAVAILABLE"
    assert details["title"] == "Model Unavailable"
    # By default, client_detail uses the safe default message
    assert details["detail"] == "The requested model is temporarily unavailable."
    assert details["instance"] == "/v1/completions"

    # Explicit safe_detail override is retained on instance but client_detail uses controlled default
    custom_err = ModelUnavailableError(
        "Internal capacity timeout in us-east-1",
        safe_detail="The requested model is currently overloaded. Please try again later.",
    )
    custom_details = custom_err.to_problem_details()
    assert custom_details["detail"] == "The requested model is temporarily unavailable."


# ==============================================================================
# 3. Global Exception Handler Tests (Integration with FastAPI App)
# ==============================================================================


def _fake_response() -> Response:
    return Response(
        output_text="Success",
        model_id="gpt-4o-mini",
        provider="openai",
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.00001,
        latency_ms=50.0,
    )


def test_application_error_handler_integration() -> None:
    """Verify that raised ApplicationError returns RFC 7807 response with correct status and safe detail."""
    app = create_app()

    @app.get("/test/provider-rate-limit")
    def rate_limit_endpoint():
        raise ProviderRateLimitError("Rate limit exceeded for provider Anthropic: key sk-ant-secret12345")

    with TestClient(app) as client:
        resp = client.get("/test/provider-rate-limit")

    assert resp.status_code == 429
    assert resp.headers["content-type"] == PROBLEM_JSON_MEDIA_TYPE
    body = resp.json()
    assert body["status"] == 429
    assert body["error_code"] == "PROVIDER_RATE_LIMIT_EXCEEDED"
    assert body["title"] == "Provider Rate Limit Exceeded"
    assert body["detail"] == "Upstream model provider rate limit exceeded."
    assert "sk-ant-secret12345" not in resp.text
    assert body["instance"] == "/test/provider-rate-limit"


def test_provider_request_error_returns_502_problem_details() -> None:
    """Verify that ProviderRequestError in completions returns 502 with generic client detail."""
    app = create_app()
    with patch(
        "llm_cost_router.api.routes.dispatch_completion",
        side_effect=ProviderRequestError("OpenAI API unreachable with secret key sk-proj-1234567890"),
    ):
        with TestClient(app) as client:
            resp = client.post("/v1/completions", json={"prompt": "Hello"})

    assert resp.status_code == 502
    assert resp.headers["content-type"] == PROBLEM_JSON_MEDIA_TYPE
    body = resp.json()
    assert body["status"] == 502
    assert body["error_code"] == "PROVIDER_REQUEST_FAILED"
    assert body["title"] == "Provider Request Failed"
    assert body["detail"] == "Upstream model provider request failed."
    assert "sk-proj-1234567890" not in resp.text
    assert body["instance"] == "/v1/completions"


def test_validation_error_handler_sanitizes_sensitive_inputs() -> None:
    """Verify that request validation errors return 422 Problem Details and do NOT echo input."""
    app = create_app()
    sensitive_token = "sk-proj-secret_token_that_must_not_be_echoed_123456789"

    with TestClient(app) as client:
        # Empty prompt triggers min_length validation error
        resp = client.post("/v1/completions", json={"prompt": ""})

    assert resp.status_code == 422
    assert resp.headers["content-type"] == PROBLEM_JSON_MEDIA_TYPE
    body = resp.json()
    assert body["status"] == 422
    assert body["error_code"] == "VALIDATION_ERROR"
    assert body["title"] == "Validation Error"
    assert "errors" in body
    assert isinstance(body["errors"], list)
    assert len(body["errors"]) > 0

    first_err = body["errors"][0]
    assert first_err["field"] == "prompt"
    assert "message" in first_err
    assert "type" in first_err
    # Crucially ensure input value is NOT echoed in the response
    assert "input" not in first_err
    assert sensitive_token not in resp.text


def test_http_exception_normalization() -> None:
    """Verify that HTTPExceptions are normalized to RFC 7807 with safe header filtering."""
    app = create_app()

    @app.get("/test/custom-http-error")
    def custom_http_error():
        raise HTTPException(
            status_code=403,
            detail="Access denied to model tier",
            headers={
                "Retry-After": "60",
                "WWW-Authenticate": "Bearer",
                "X-Custom-Secret": "leaked-secret-value",
            },
        )

    with TestClient(app) as client:
        resp = client.get("/test/custom-http-error")

    assert resp.status_code == 403
    assert resp.headers["content-type"] == PROBLEM_JSON_MEDIA_TYPE
    # Safe headers preserved
    assert resp.headers["retry-after"] == "60"
    assert resp.headers["www-authenticate"] == "Bearer"
    # Unsafe custom headers filtered out
    assert "x-custom-secret" not in resp.headers
    body = resp.json()
    assert body["status"] == 403
    assert body["title"] == "Forbidden"
    assert body["detail"] == "Access denied to model tier"
    assert body["error_code"] == "HTTP_403"
    assert body["instance"] == "/test/custom-http-error"


def test_unexpected_exception_returns_generic_500_without_leakage() -> None:
    """Verify that unexpected internal exceptions return safe generic 500 without stack trace."""
    app = create_app()

    @app.get("/test/crash")
    def crash_endpoint():
        # Raise unexpected internal error with simulated sensitive internal path / SQL
        raise RuntimeError("SELECT password_hash FROM users WHERE id=1 failed in /var/internal/db.py:99")

    # raise_server_exceptions=False tells TestClient to receive the 500 response rather than re-raising
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/test/crash")

    assert resp.status_code == 500
    assert resp.headers["content-type"] == PROBLEM_JSON_MEDIA_TYPE
    body = resp.json()
    assert body["status"] == 500
    assert body["error_code"] == "INTERNAL_SERVER_ERROR"
    assert body["title"] == "Internal Server Error"
    # Client message must be generic
    assert body["detail"] == "An unexpected internal server error occurred. Please contact system support."
    # Sensitive internal SQL or file path MUST NOT appear in the client response
    assert "password_hash" not in resp.text
    assert "/var/internal/db.py" not in resp.text
    assert "Traceback" not in resp.text


def test_structured_error_logging_with_redaction() -> None:
    """Verify that unhandled exceptions are logged via T011 with sensitive redaction."""
    stream = io.StringIO()
    settings = Settings(environment="production", log_level="DEBUG", postgres_password="test_production_pw")
    setup_logging(settings=settings, force_json=True, stream=stream)

    app = create_app()
    secret_key = "sk-proj-leakedsecretkey99887766554433221100"

    @app.get("/test/leak-crash")
    def leak_crash_endpoint():
        raise ValueError(f"Crash with sensitive key {secret_key}")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/test/leak-crash")

    assert resp.status_code == 500

    log_output = stream.getvalue()
    # The client response must not have the secret key
    assert secret_key not in resp.text

    # The log output must record the classified exception type without leaking secret or traceback
    assert secret_key not in log_output
    assert "ValueError" in log_output
    assert "Traceback" not in log_output


# ==============================================================================
# 4. T012-C1 Regression Tests (Sanitization & Exception Handling Gaps)
# ==============================================================================


def test_application_error_client_detail_sanitizes_simulated_secrets() -> None:
    """Requirement 1: ApplicationError with simulated secrets in message returns safe client_detail."""
    app = create_app()

    @app.get("/test/secret-app-error")
    def secret_app_error():
        raise ApplicationError("Internal error connecting with secret password=secret_pw123")

    @app.get("/test/secret-config-error")
    def secret_config_error():
        raise ConfigurationError("Missing configuration for API key sk-proj-supersecret998877")

    @app.get("/test/secret-db-error")
    def secret_db_error():
        raise DatabaseConnectionError("Postgres connection failed: postgresql://admin:pw9988@host:5432/db")

    with TestClient(app) as client:
        # Generic ApplicationError
        resp1 = client.get("/test/secret-app-error")
        assert resp1.status_code == 500
        assert resp1.json()["detail"] == "An internal application error occurred."
        assert "secret_pw123" not in resp1.text

        # ConfigurationError
        resp2 = client.get("/test/secret-config-error")
        assert resp2.status_code == 500
        assert resp2.json()["detail"] == "A server configuration error occurred."
        assert "sk-proj-supersecret998877" not in resp2.text

        # DatabaseConnectionError
        resp3 = client.get("/test/secret-db-error")
        assert resp3.status_code == 500
        assert resp3.json()["detail"] == "Database connection failed."
        assert "pw9988" not in resp3.text


def test_provider_error_sensitive_content_sanitization() -> None:
    """Requirement 2: ProviderError with sensitive diagnostic content returns safe client_detail."""
    app = create_app()

    @app.get("/test/secret-provider-error")
    def secret_provider_error():
        raise ProviderError(
            "Upstream OpenAI returned 401 Unauthorized for key "
            "sk-proj-supersecretkey998877665544332211 at https://api.openai.com/v1/chat/completions"
        )

    with TestClient(app) as client:
        resp = client.get("/test/secret-provider-error")

    assert resp.status_code == 502
    body = resp.json()
    assert body["status"] == 502
    assert body["error_code"] == "PROVIDER_ERROR"
    assert body["detail"] == "An upstream model provider error occurred."
    assert "sk-proj-supersecretkey998877665544332211" not in resp.text
    assert "https://api.openai.com" not in resp.text


def test_http_exception_unsafe_sql_path_and_structured_dict_details() -> None:
    """Requirement 3: HTTPException with unsafe SQL/path or structured dict is safely sanitized."""
    app = create_app()

    @app.get("/test/unsafe-sql-http-error")
    def unsafe_sql_http_error():
        raise HTTPException(
            status_code=500,
            detail="OperationalError: no such table: users in /app/db/router.db SELECT password FROM secrets",
        )

    @app.get("/test/dict-detail-http-error")
    def dict_detail_http_error():
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Invalid token header",
                "token": "Bearer sk-proj-sensitive1234567890",
                "path": "/etc/secrets/keys.json",
            },
        )

    with TestClient(app) as client:
        # SQL and file path in 500 detail must be sanitized to standard phrase
        resp1 = client.get("/test/unsafe-sql-http-error")
        assert resp1.status_code == 500
        assert resp1.json()["detail"] == "Internal Server Error"
        assert "SELECT" not in resp1.text
        assert "password" not in resp1.text
        assert "/app/db" not in resp1.text

        # Structured dict in 400 detail must redact tokens and paths
        resp2 = client.get("/test/dict-detail-http-error")
        assert resp2.status_code == 400
        assert "sk-proj-sensitive1234567890" not in resp2.text
        assert "/etc/secrets" not in resp2.text


def test_validation_error_strips_input_and_redacts_echoed_secret() -> None:
    """Requirement 4: Request validation error echoes no input and redacts sensitive error messages."""
    app = create_app()

    class SecretPayload(BaseModel):
        secret_key: str

        @field_validator("secret_key")
        @classmethod
        def validate_secret(cls, v: str) -> str:
            if "sk-proj" in v:
                raise ValueError(f"Secret credentials like '{v}' are not accepted here")
            return v

    @app.post("/test/validate-secret")
    def validate_secret_endpoint(payload: SecretPayload):
        return {"status": "ok"}

    sensitive_token = "sk-proj-supersecretvalue998877665544332211"

    with TestClient(app) as client:
        resp = client.post("/test/validate-secret", json={"secret_key": sensitive_token})

    assert resp.status_code == 422
    body = resp.json()
    assert body["status"] == 422
    assert body["error_code"] == "VALIDATION_ERROR"
    assert "errors" in body

    first_err = body["errors"][0]
    # Unregistered test-fixture field names must resolve to "payload"
    assert first_err["field"] == "payload"
    # input field must be completely absent
    assert "input" not in first_err
    # The message must NOT contain the sensitive token unredacted
    assert sensitive_token not in resp.text
    assert "[REDACTED]" in first_err["message"]


def test_provider_failure_persists_classified_error_not_raw_string() -> None:
    """Requirement 5: Provider failure during completion persists classified error code, not raw exception."""
    app = create_app()
    sensitive_raw_string = "OpenAI 500 Internal Error: Bearer sk-proj-rawsecretkey1234567890 at https://api.openai.com"

    with patch(
        "llm_cost_router.api.routes.dispatch_completion",
        side_effect=ProviderRequestError(sensitive_raw_string),
    ):
        with TestClient(app) as client:
            resp = client.post("/v1/completions", json={"prompt": "Classify this prompt"})

    assert resp.status_code == 502
    assert "sk-proj-rawsecretkey1234567890" not in resp.text

    # Verify SQLite database persistence
    with get_connection() as conn:
        row = conn.execute(
            "SELECT error, provider, model_id FROM request_log ORDER BY id DESC LIMIT 1"
        ).fetchone()

    assert row is not None
    error_column, provider, model_id = row
    # Must be standardized classification string
    assert error_column == "[OPENAI] PROVIDER_REQUEST_FAILED"
    # Must NOT contain raw exception string, sensitive tokens, or URLs
    assert sensitive_raw_string not in error_column
    assert "sk-proj" not in error_column


def test_verifier_provider_failure_logs_diagnostic_metadata_not_raw_string() -> None:
    """Requirement 6: Verification failure logs classified diagnostic metadata, not raw provider error."""
    init_db()
    stream = io.StringIO()
    settings = Settings(environment="production", log_level="WARNING", postgres_password="test_production_pw")
    setup_logging(settings=settings, force_json=True, stream=stream)

    request_id = log_request(
        prompt="Sample prompt for verification",
        tier=1,
        model_id="gpt-4o-mini",
        provider="openai",
    )

    sensitive_verifier_error = "Anthropic timeout: Bearer sk-ant-secretkey998877 on https://api.anthropic.com"

    with patch(
        "llm_cost_router.verification.verifier.send_request",
        side_effect=ProviderRequestError(sensitive_verifier_error),
    ):
        # Must not raise
        verify_response(request_id, "Sample prompt for verification", "Candidate output", 1)

    log_output = stream.getvalue()
    # Ensure sensitive error string and secret are not logged
    assert sensitive_verifier_error not in log_output
    assert "sk-ant-secretkey998877" not in log_output
    assert "https://api.anthropic.com" not in log_output

    # Verify classified diagnostic metadata in JSON log
    log_record = json.loads(log_output.strip().splitlines()[-1])
    assert log_record["level"] == "WARNING"
    assert log_record["logger"] == "llm_cost_router.verification.verifier"
    ctx = log_record["context"]
    assert ctx["request_id"] == request_id
    assert ctx["evaluation_status"] == "provider_error"
    assert ctx["parsing_failure_reason"] == "Judge provider request error"
    assert ctx["error_code"] == "PROVIDER_REQUEST_FAILED"
    assert ctx["error_type"] == "ProviderRequestError"


def test_routing_config_propagation_without_redundant_wrapping() -> None:
    """Requirement 7: InvalidRoutingConfigError propagates cleanly through update_routing_config."""
    app = create_app()

    with TestClient(app) as client:
        resp = client.put(
            "/v1/routing-config",
            json={
                "routing": {
                    "tier_1": "non-existent-unknown-model",
                    "tier_2": "gpt-4o-mini",
                    "tier_3": "claude-3-5-sonnet",
                }
            },
        )

    assert resp.status_code == 422
    assert resp.headers["content-type"] == PROBLEM_JSON_MEDIA_TYPE
    body = resp.json()
    assert body["status"] == 422
    assert body["error_code"] == "INVALID_ROUTING_CONFIG"
    assert body["title"] == "Invalid Routing Configuration"
    assert body["detail"] == "The routing configuration is invalid."
    assert body["instance"] == "/v1/routing-config"


def test_invalid_routing_config_error_value_error_compatibility() -> None:
    """Requirement 8: InvalidRoutingConfigError preserves backward compatibility with ValueError."""
    assert issubclass(InvalidRoutingConfigError, ValueError)
    assert issubclass(InvalidRoutingConfigError, ApplicationError)

    caught = False
    try:
        raise InvalidRoutingConfigError("Invalid model configuration")
    except ValueError as exc:
        caught = True
        assert isinstance(exc, InvalidRoutingConfigError)
        assert exc.error_code == "INVALID_ROUTING_CONFIG"
        assert exc.http_status == 422
        assert exc.client_detail == "The routing configuration is invalid."

    assert caught is True


# ==============================================================================
# 5. T012-C2 Regression Tests (Client Error Trust Boundaries Hardening)
# ==============================================================================


def test_unsafe_safe_detail_overrides_fall_back_to_safe_defaults() -> None:
    """Requirement 1: Unsafe safe_detail overrides fall back to safe defaults without leaking."""
    # Database connection string in safe_detail
    err1 = ApplicationError(
        "DB connection error",
        safe_detail="postgresql://admin:secret123@db.prod.internal:5432/secrets",
    )
    assert err1.client_detail == "An internal application error occurred."
    assert "postgresql" not in err1.client_detail
    assert "secret123" not in err1.client_detail

    # File path in safe_detail
    err2 = ApplicationError("Path error", safe_detail="Error at /var/www/internal/app.py:99")
    assert err2.client_detail == "An internal application error occurred."
    assert "/var/www" not in err2.client_detail

    # SQL query in safe_detail
    err3 = ApplicationError("SQL error", safe_detail="SELECT password FROM users WHERE id=1")
    assert err3.client_detail == "An internal application error occurred."
    assert "SELECT" not in err3.client_detail

    # Credential / token pattern in safe_detail
    err4 = ApplicationError(
        "Token error", safe_detail="Failed using key sk-proj-1234567890abcdef12345678"
    )
    assert err4.client_detail == "An internal application error occurred."
    assert "sk-proj" not in err4.client_detail

    # Exceedingly long detail
    err5 = ApplicationError("Long detail", safe_detail="A" * 300)
    assert err5.client_detail == "An internal application error occurred."

    # In FastAPI app
    app = create_app()

    @app.get("/test/unsafe-safe-detail")
    def unsafe_safe_detail_route():
        raise ModelUnavailableError(
            "Internal model overload",
            safe_detail="postgresql://user:pass@host:5432/sensitive_db",
        )

    with TestClient(app) as client:
        resp = client.get("/test/unsafe-safe-detail")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == 503
    assert body["detail"] == "The requested model is temporarily unavailable."
    assert "postgresql" not in resp.text
    assert "sensitive_db" not in resp.text

    # Even if clean text is passed to safe_detail, client_detail strictly uses predefined message
    valid_err = ModelUnavailableError(
        "Internal overload",
        safe_detail="Model capacity exceeded. Please retry.",
    )
    assert valid_err.client_detail == "The requested model is temporarily unavailable."


def test_arbitrary_http_4xx_messages_do_not_expose_unrecognized_secrets() -> None:
    """Requirement 2: Arbitrary 4xx messages cannot expose unrecognized secrets or internal URLs."""
    app = create_app()

    @app.get("/test/secret-400")
    def secret_400():
        raise HTTPException(status_code=400, detail="Custom token rejected: custom_secret_token_12345")

    @app.get("/test/url-404")
    def url_404():
        raise HTTPException(status_code=404, detail="Resource at http://internal.infra.corp/keys not found")

    @app.get("/test/legitimate-403")
    def legitimate_403():
        raise HTTPException(status_code=403, detail="Access denied to model tier")

    with TestClient(app) as client:
        # Secret in 400 must be sanitized to standard phrase
        resp1 = client.get("/test/secret-400")
        assert resp1.status_code == 400
        assert resp1.json()["detail"] == "Bad Request"
        assert "custom_secret_token_12345" not in resp1.text

        # Internal URL in 404 must be sanitized to standard phrase
        resp2 = client.get("/test/url-404")
        assert resp2.status_code == 404
        assert resp2.json()["detail"] == "Not Found"
        assert "internal.infra.corp" not in resp2.text

        # Legitimate safe detail preserved
        resp3 = client.get("/test/legitimate-403")
        assert resp3.status_code == 403
        assert resp3.json()["detail"] == "Access denied to model tier"


def test_cors_headers_cannot_be_injected_via_exception_headers() -> None:
    """Requirement 3: CORS headers are strictly excluded from exception response forwarding."""
    app = create_app()

    @app.get("/test/cors-inject")
    def cors_inject():
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Expose-Headers": "X-Secret",
                "Retry-After": "30",
            },
        )

    with TestClient(app) as client:
        resp = client.get("/test/cors-inject")

    assert resp.status_code == 400
    # Safe header preserved
    assert resp.headers["retry-after"] == "30"
    # CORS headers must be completely absent from exception response
    assert "access-control-allow-origin" not in resp.headers
    assert "access-control-expose-headers" not in resp.headers


def test_response_header_value_validation_and_crlf_rejection() -> None:
    """Requirement 4: Response header values are validated and CRLF injections are rejected."""
    app = create_app()

    @app.get("/test/crlf-retry-after")
    def crlf_retry_after():
        raise HTTPException(
            status_code=429,
            detail="Too Many Requests",
            headers={"Retry-After": "60\r\nInjected-Header: evil"},
        )

    @app.get("/test/invalid-retry-after")
    def invalid_retry_after():
        raise HTTPException(
            status_code=429,
            detail="Too Many Requests",
            headers={"Retry-After": "not-a-number"},
        )

    @app.get("/test/valid-retry-after")
    def valid_retry_after():
        raise HTTPException(
            status_code=429,
            detail="Too Many Requests",
            headers={"Retry-After": "120"},
        )

    @app.get("/test/crlf-www-authenticate")
    def crlf_www_auth():
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer\r\nSet-Cookie: session=1"},
        )

    @app.get("/test/valid-www-authenticate")
    def valid_www_auth():
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": 'Bearer realm="llm-cost-autopilot"'},
        )

    @app.get("/test/open-redirect-location")
    def open_redirect_location():
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={"Location": "https://malicious-attacker.com/steal"},
        )

    @app.get("/test/safe-relative-location")
    def safe_relative_location():
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={"Location": "/v1/models"},
        )

    with TestClient(app) as client:
        # CRLF Retry-After stripped
        r1 = client.get("/test/crlf-retry-after")
        assert "retry-after" not in r1.headers
        assert "injected-header" not in r1.headers

        # Invalid format Retry-After stripped
        r2 = client.get("/test/invalid-retry-after")
        assert "retry-after" not in r2.headers

        # Valid numeric Retry-After preserved
        r3 = client.get("/test/valid-retry-after")
        assert r3.headers["retry-after"] == "120"

        # CRLF WWW-Authenticate stripped
        r4 = client.get("/test/crlf-www-authenticate")
        assert "www-authenticate" not in r4.headers
        assert "set-cookie" not in r4.headers

        # Valid WWW-Authenticate preserved
        r5 = client.get("/test/valid-www-authenticate")
        assert r5.headers["www-authenticate"] == 'Bearer realm="llm-cost-autopilot"'

        # Absolute open-redirect Location stripped
        r6 = client.get("/test/open-redirect-location")
        assert "location" not in r6.headers

        # Location headers are completely excluded from error responses to eliminate open-redirect risk
        r7 = client.get("/test/safe-relative-location")
        assert "location" not in r7.headers


def test_short_validation_inputs_cannot_be_reflected() -> None:
    """Requirement 5: Short validation inputs (1-3 chars) cannot be reflected in error messages."""
    app = create_app()

    class ShortInputModel(BaseModel):
        code: str

        @field_validator("code")
        @classmethod
        def check_code(cls, v: str) -> str:
            if v in ("ab", "1", "no", "pin"):
                raise ValueError(f"Code '{v}' is invalid")
            return v

    @app.post("/test/short-input")
    def short_input_endpoint(payload: ShortInputModel):
        return {"status": "ok"}

    with TestClient(app) as client:
        # Test 2-char string
        resp1 = client.post("/test/short-input", json={"code": "ab"})
        assert resp1.status_code == 422
        body1 = resp1.json()
        assert body1.pop("request_id") == resp1.headers["x-request-id"]
        assert body1.pop("trace_id") == resp1.headers["x-trace-id"]
        assert "ab" not in str(body1)
        assert "[REDACTED]" in body1["errors"][0]["message"]
        assert "input" not in body1["errors"][0]

        # Test 1-char string
        resp2 = client.post("/test/short-input", json={"code": "1"})
        assert resp2.status_code == 422
        body2 = resp2.json()
        assert "'1'" not in resp2.text
        assert "[REDACTED]" in body2["errors"][0]["message"]


def test_numeric_and_nested_validation_inputs_cannot_leak() -> None:
    """Requirement 6: Numeric and nested validation inputs cannot leak into responses."""
    app = create_app()

    class NestedPayload(BaseModel):
        pin: int
        tags: list[str] = []

        @field_validator("pin")
        @classmethod
        def check_pin(cls, v: int) -> int:
            if v == 12345:
                raise ValueError(f"Secret pin {v} is unauthorized")
            return v

    @app.post("/test/nested-payload")
    def nested_endpoint(payload: NestedPayload):
        return {"status": "ok"}

    with TestClient(app) as client:
        resp = client.post("/test/nested-payload", json={"pin": 12345, "tags": ["admin", "secret"]})

    assert resp.status_code == 422
    body = resp.json()
    # Integer value 12345 must NOT appear in the response text
    assert body.pop("request_id") == resp.headers["x-request-id"]
    assert body.pop("trace_id") == resp.headers["x-trace-id"]
    assert "12345" not in str(body)
    assert "[REDACTED]" in body["errors"][0]["message"]
    assert "input" not in body["errors"][0]


def test_invalid_exception_metadata_overrides_are_rejected() -> None:
    """Requirement 7: ApplicationError constructor rejects invalid status, error_code, and title."""
    # HTTP status < 400
    with pytest.raises(ValueError, match="Invalid HTTP status code"):
        ApplicationError("Error", http_status=200)

    with pytest.raises(ValueError, match="Invalid HTTP status code"):
        ApplicationError("Error", http_status=100)

    # HTTP status > 599
    with pytest.raises(ValueError, match="Invalid HTTP status code"):
        ApplicationError("Error", http_status=600)

    # Empty or malformed error_code
    with pytest.raises(ValueError, match="Invalid error_code"):
        ApplicationError("Error", error_code="")

    with pytest.raises(ValueError, match="Invalid error_code"):
        ApplicationError("Error", error_code="invalid error code with spaces")

    with pytest.raises(ValueError, match="Invalid error_code"):
        ApplicationError("Error", error_code="lowercase_code")

    # Empty or malformed title
    with pytest.raises(ValueError, match="Invalid title"):
        ApplicationError("Error", title="")

    with pytest.raises(ValueError, match="Invalid title"):
        ApplicationError("Error", title="Unsafe\r\nTitle with CRLF")


def test_problem_details_status_matches_http_response_status() -> None:
    """Requirement 8: HTTP response status and Problem Details status remain consistent."""
    app = create_app()

    @app.get("/test/status-consistency-404")
    def status_404():
        raise ResourceNotFoundError("Missing resource")

    @app.get("/test/status-consistency-503")
    def status_503():
        raise ModelUnavailableError("Service busy")

    with TestClient(app) as client:
        r1 = client.get("/test/status-consistency-404")
        assert r1.status_code == 404
        assert r1.json()["status"] == 404

        r2 = client.get("/test/status-consistency-503")
        assert r2.status_code == 503
        assert r2.json()["status"] == 503


def test_provider_exception_compatibility_preserved() -> None:
    """Requirement 9: Preserves provider exception types and standard inheritance."""
    assert TypesProviderRequestError is ProviderRequestError
    assert TypesUnsupportedProviderError is UnsupportedProviderError
    assert issubclass(ModelNotFoundError, KeyError)
    assert issubclass(InvalidRoutingConfigError, ValueError)


def test_successful_api_endpoints_unaffected() -> None:
    """Requirement 10: Existing successful API endpoints remain operational and conform to schema."""
    app = create_app()

    with TestClient(app) as client:
        resp_models = client.get("/v1/models")
        assert resp_models.status_code == 200
        models_data = resp_models.json()
        assert "models" in models_data
        assert len(models_data["models"]) > 0

        resp_stats = client.get("/v1/stats")
        assert resp_stats.status_code == 200
        stats_data = resp_stats.json()
        assert "total_requests" in stats_data


# ==============================================================================
# 6. T012-C3 Adversarial Regression Tests (Safe by Construction)
# ==============================================================================


def test_adversarial_safe_detail_unknown_secret_and_pii() -> None:
    """Cases 1 & 2: Unknown arbitrary secret and PII passed via safe_detail cannot reach client responses."""
    unknown_secret = "CORP_INTERNAL_PROPRIETARY_SECRET_TOKEN_998877_ALPHA_OMEGA"
    unknown_pii = "Patient SSN: 000-12-3456 DOB: 1980-01-01 MRN: #MRN-99887766"

    # Direct ApplicationError inspection
    err1 = ApplicationError("Internal error", safe_detail=unknown_secret)
    assert err1.client_detail == "An internal application error occurred."
    assert unknown_secret not in err1.client_detail

    err2 = ApplicationError("Internal error", safe_detail=unknown_pii)
    assert err2.client_detail == "An internal application error occurred."
    assert unknown_pii not in err2.client_detail

    # In FastAPI application response
    app = create_app()

    @app.get("/test/adversarial-safe-detail-secret")
    def safe_detail_secret_route():
        raise ModelUnavailableError("Model issue", safe_detail=unknown_secret)

    @app.get("/test/adversarial-safe-detail-pii")
    def safe_detail_pii_route():
        raise ModelUnavailableError("Model issue", safe_detail=unknown_pii)

    with TestClient(app) as client:
        r1 = client.get("/test/adversarial-safe-detail-secret")
        assert r1.status_code == 503
        assert r1.json()["detail"] == "The requested model is temporarily unavailable."
        assert unknown_secret not in r1.text

        r2 = client.get("/test/adversarial-safe-detail-pii")
        assert r2.status_code == 503
        assert r2.json()["detail"] == "The requested model is temporarily unavailable."
        assert unknown_pii not in r2.text
        assert "000-12-3456" not in r2.text


def test_adversarial_http_4xx_detail_unknown_secret() -> None:
    """Case 3: Arbitrary custom HTTP 4xx detail with unrecognized secret cannot reach clients."""
    app = create_app()
    unrecognized_secret = "custom_unrecognized_auth_node_failure_xyz998877_internal_only"

    @app.get("/test/adversarial-400-secret")
    def adversarial_400():
        raise HTTPException(status_code=400, detail=f"Custom error: {unrecognized_secret}")

    with TestClient(app) as client:
        resp = client.get("/test/adversarial-400-secret")

    assert resp.status_code == 400
    # Must fall back strictly to standard HTTP status phrase "Bad Request"
    assert resp.json()["detail"] == "Bad Request"
    assert unrecognized_secret not in resp.text


def test_adversarial_network_path_and_encoded_redirect_headers() -> None:
    """Cases 4, 5, 6: Network-path, encoded network-path, and backslash redirects are rejected."""
    app = create_app()

    @app.get("/test/network-path-location")
    def network_path_location():
        # Case 4: Network-path Location header: //evil.example/path
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={"Location": "//evil.example/path"},
        )

    @app.get("/test/encoded-network-path-location")
    def encoded_network_path_location():
        # Case 5: Encoded network-path redirect: /%2f%2fevil.example
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={"Location": "/%2f%2fevil.example"},
        )

    @app.get("/test/backslash-redirect-location")
    def backslash_redirect_location():
        # Case 6: Backslash-based redirect attempts
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={"Location": "/\\evil.example"},
        )

    @app.get("/test/encoded-backslash-location")
    def encoded_backslash_location():
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={"Location": "/%5c%5cevil.example"},
        )

    with TestClient(app) as client:
        r1 = client.get("/test/network-path-location")
        assert "location" not in r1.headers

        r2 = client.get("/test/encoded-network-path-location")
        assert "location" not in r2.headers

        r3 = client.get("/test/backslash-redirect-location")
        assert "location" not in r3.headers

        r4 = client.get("/test/encoded-backslash-location")
        assert "location" not in r4.headers


def test_adversarial_header_control_characters_and_formats() -> None:
    """Cases 7, 8, 9: Header control characters, invalid HTTP-date, and malformed auth are rejected."""
    app = create_app()

    @app.get("/test/tab-retry-after")
    def tab_retry_after():
        # Case 7: Tab control character
        raise HTTPException(
            status_code=429,
            detail="Too Many Requests",
            headers={"Retry-After": "60\tseconds"},
        )

    @app.get("/test/null-byte-header")
    def null_byte_header():
        # Case 7: NUL control character
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer\0evil"},
        )

    @app.get("/test/invalid-http-date")
    def invalid_http_date():
        # Case 8: Invalid HTTP-date in Retry-After (impossible day/time)
        raise HTTPException(
            status_code=429,
            detail="Too Many Requests",
            headers={"Retry-After": "Wed, 35 Oct 2026 99:99:99 GMT"},
        )

    @app.get("/test/valid-http-date")
    def valid_http_date():
        # Case 8: Valid HTTP-date in Retry-After
        raise HTTPException(
            status_code=429,
            detail="Too Many Requests",
            headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"},
        )

    @app.get("/test/malformed-www-authenticate")
    def malformed_www_auth():
        # Case 9: Malformed / unapproved auth scheme (Digest instead of Bearer/Basic)
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": 'Digest realm="test"'},
        )

    with TestClient(app) as client:
        # Tab control char stripped
        r1 = client.get("/test/tab-retry-after")
        assert "retry-after" not in r1.headers

        # NUL byte stripped
        r2 = client.get("/test/null-byte-header")
        assert "www-authenticate" not in r2.headers

        # Invalid HTTP-date stripped
        r3 = client.get("/test/invalid-http-date")
        assert "retry-after" not in r3.headers

        # Valid HTTP-date preserved
        r4 = client.get("/test/valid-http-date")
        assert r4.headers["retry-after"] == "Wed, 21 Oct 2026 07:28:00 GMT"

        # Malformed / unsupported auth scheme stripped
        r5 = client.get("/test/malformed-www-authenticate")
        assert "www-authenticate" not in r5.headers


def test_adversarial_malicious_field_names_and_transformed_validators() -> None:
    """Cases 10, 11, 12, 13: Malicious field names, short/numeric inputs, nested data, and transformed validators."""
    app = create_app()

    class StrictModel(BaseModel):
        model_config = {"extra": "forbid"}
        username: str

    class TransformedModel(BaseModel):
        token: str

        @field_validator("token")
        @classmethod
        def validate_token(cls, v: str) -> str:
            # Case 13: Validator transforms/hashes input and includes hash in exception message
            transformed = f"HASH_{v[::-1]}_CHECKSUM_SECRET_TOKEN_9988"
            raise ValueError(f"Checksum mismatch for token hash: {transformed}")

    @app.post("/test/strict-endpoint")
    def strict_endpoint(payload: StrictModel):
        return {"status": "ok"}

    @app.post("/test/transformed-endpoint")
    def transformed_endpoint(payload: TransformedModel):
        return {"status": "ok"}

    with TestClient(app) as client:
        # Case 10: Attacker provides malicious JSON field name containing a secret
        stolen_key_field = "sk-proj-stolen-credential-key-999888777"
        resp1 = client.post("/test/strict-endpoint", json={"username": "alice", stolen_key_field: "value"})
        assert resp1.status_code == 422
        body1 = resp1.json()
        # The malicious field name must NOT be reflected
        assert stolen_key_field not in resp1.text
        assert body1["errors"][0]["field"] == "payload"

        # Case 10: Attacker provides XSS tag in field name
        xss_field = "<script>alert(1)</script>"
        resp2 = client.post("/test/strict-endpoint", json={"username": "alice", xss_field: "value"})
        assert resp2.status_code == 422
        body2 = resp2.json()
        assert xss_field not in resp2.text
        assert body2["errors"][0]["field"] == "payload"

        # Case 11 & 12: Submitting short string, numeric, and nested array/dict
        resp3 = client.post(
            "/test/strict-endpoint",
            json={"username": 99999, "nested_dict": {"secret_code": "secret123"}, "nested_arr": [1, 2, 3]},
        )
        assert resp3.status_code == 422
        assert "secret123" not in resp3.text

        # Case 13: Transformed validator message must never leak raw transformed secret
        sensitive_input = "sensitive_raw_auth_key"
        resp4 = client.post("/test/transformed-endpoint", json={"token": sensitive_input})
        assert resp4.status_code == 422
        body4 = resp4.json()
        # Raw validator message with transformed hash must NOT be in client response
        assert "HASH_" not in resp4.text
        assert "CHECKSUM_SECRET_TOKEN_9988" not in resp4.text
        assert sensitive_input not in resp4.text
        # Controlled message must be returned
        assert body4["errors"][0]["message"] == "Invalid value provided: [REDACTED]."


def test_adversarial_metadata_validation_does_not_leak_rejected_values() -> None:
    """Cases 14 & 15: Invalid exception metadata containing a secret does not leak rejected values in ValueError."""
    sensitive_token = "sk-proj-confidential-secret-key-that-must-never-be-interpolated-998877"

    # Case 14 & 15: Rejected http_status
    with pytest.raises(ValueError) as exc1:
        ApplicationError("Error", http_status=sensitive_token)  # type: ignore[arg-type]
    err_msg1 = str(exc1.value)
    assert sensitive_token not in err_msg1
    assert "Invalid HTTP status code" in err_msg1

    # Case 14 & 15: Rejected error_code
    with pytest.raises(ValueError) as exc2:
        ApplicationError("Error", error_code=sensitive_token)
    err_msg2 = str(exc2.value)
    assert sensitive_token not in err_msg2
    assert "Invalid error_code" in err_msg2

    # Case 14 & 15: Rejected title containing secret
    with pytest.raises(ValueError) as exc3:
        ApplicationError("Error", title=f"Title\r\n{sensitive_token}")
    err_msg3 = str(exc3.value)
    assert sensitive_token not in err_msg3
    assert "Invalid title" in err_msg3


def test_standard_provider_error_mappings_and_schemas_intact() -> None:
    """Cases 16 & 17: Standard provider error mappings and existing schemas remain completely intact."""
    # Case 16: Provider error mappings
    err_req = ProviderRequestError("Req failed")
    assert err_req.http_status == 502
    assert err_req.error_code == "PROVIDER_REQUEST_FAILED"
    assert err_req.client_detail == "Upstream model provider request failed."

    err_rl = ProviderRateLimitError("Rate limit")
    assert err_rl.http_status == 429
    assert err_rl.error_code == "PROVIDER_RATE_LIMIT_EXCEEDED"
    assert err_rl.client_detail == "Upstream model provider rate limit exceeded."

    err_to = ProviderTimeoutError("Timeout")
    assert err_to.http_status == 504
    assert err_to.error_code == "PROVIDER_TIMEOUT"
    assert err_to.client_detail == "Upstream model provider request timed out."

    err_un = ProviderUnavailableError("Unavailable")
    assert err_un.http_status == 503
    assert err_un.error_code == "PROVIDER_UNAVAILABLE"
    assert err_un.client_detail == "Upstream model provider is temporarily unavailable."

    # Case 17: Successful API responses retain existing schema
    app = create_app()
    with TestClient(app) as client:
        r_models = client.get("/v1/models")
        assert r_models.status_code == 200
        assert "models" in r_models.json()

        r_stats = client.get("/v1/stats")
        assert r_stats.status_code == 200
        assert "total_requests" in r_stats.json()


# ==============================================================================
# 7. T012-C3-R1 Regression Tests (Final Logging & Metadata Security Corrections)
# ==============================================================================


def test_unhandled_exception_normal_logging_does_not_leak_unmatched_secret_or_traceback() -> None:
    """Correction A: Normal application log output never exposes raw exception messages, chains, or tracebacks."""
    stream = io.StringIO()
    # Normal production application logging at INFO level
    settings = Settings(environment="production", log_level="INFO", postgres_password="test_production_pw")
    setup_logging(settings=settings, force_json=True, stream=stream)

    app = create_app()
    # Arbitrary sensitive secret that matches NO known regex pattern
    arbitrary_secret = "NON_PATTERN_MATCHING_ENTERPRISE_INTERNAL_TOKEN_XYZ99887766554433"

    @app.get("/test/unmatched-secret-crash")
    def unmatched_secret_crash():
        raise RuntimeError(f"Database cluster partition failed with raw internal secret: {arbitrary_secret}")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/test/unmatched-secret-crash")

    assert resp.status_code == 500
    assert arbitrary_secret not in resp.text
    body = resp.json()
    assert body["status"] == 500
    assert body["error_code"] == "INTERNAL_SERVER_ERROR"

    log_output = stream.getvalue()
    # Normal application log MUST NOT contain the arbitrary secret
    assert arbitrary_secret not in log_output
    # MUST NOT contain raw exception message
    assert "Database cluster partition failed" not in log_output
    # MUST NOT contain traceback or stack trace in normal application logs
    assert "Traceback" not in log_output
    assert "stacktrace" not in log_output
    # Must contain safe classified metadata
    assert "RuntimeError" in log_output


def test_validation_field_name_trust_boundary() -> None:
    """Correction B: Validation field names are validated against known schemas and untrusted names return 'payload'."""
    app = create_app()

    class StrictModel(BaseModel):
        model_config = {"extra": "forbid"}
        prompt: str = Field(min_length=1)

    class NestedRoutingModel(BaseModel):
        routing: dict[str, str]

    @app.post("/test/strict-field-endpoint")
    def strict_endpoint(payload: StrictModel):
        return {"status": "ok"}

    @app.post("/test/nested-field-endpoint")
    def nested_endpoint(payload: NestedRoutingModel):
        return {"status": "ok"}

    with TestClient(app) as client:
        # Case B1: Unknown ordinary-looking field name
        resp1 = client.post("/test/strict-field-endpoint", json={"prompt": "hello", "user_account_id_99": "val"})
        assert resp1.status_code == 422
        body1 = resp1.json()
        assert "user_account_id_99" not in resp1.text
        assert body1["errors"][0]["field"] == "payload"

        # Case B2: Nested dictionary keys with untrusted / attacker-injected name
        resp2 = client.post("/test/nested-field-endpoint", json={"routing": {"injected_untrusted_key": 12345}})
        assert resp2.status_code == 422
        body2 = resp2.json()
        assert "injected_untrusted_key" not in resp2.text
        assert body2["errors"][0]["field"] == "payload"

        # Case B3: Credential-like field names
        resp3 = client.post(
            "/test/strict-field-endpoint",
            json={"prompt": "hello", "AIzaSyD_attacker_controlled_credential_key": "val"},
        )
        assert resp3.status_code == 422
        body3 = resp3.json()
        assert "AIzaSyD" not in resp3.text
        assert body3["errors"][0]["field"] == "payload"

        # Case B4: Legitimate known request fields preserved
        resp4 = client.post("/test/strict-field-endpoint", json={"prompt": ""})
        assert resp4.status_code == 422
        body4 = resp4.json()
        assert body4["errors"][0]["field"] == "prompt"


def test_request_path_and_instance_do_not_expose_sensitive_segments() -> None:
    """Correction C: Problem Details instance and log paths do not expose arbitrary sensitive path segments."""
    stream = io.StringIO()
    settings = Settings(environment="production", log_level="INFO", postgres_password="test_production_pw")
    setup_logging(settings=settings, force_json=True, stream=stream)

    app = create_app()

    # Parameterized route with dynamic path parameter
    @app.get("/v1/records/{record_id}")
    def records_endpoint(record_id: str):
        raise HTTPException(status_code=400, detail="Bad Request")

    sensitive_path_secret = "SECRET_TOKEN_XYZ_ALPHA_BETA_998877_TOP_SECRET"
    sensitive_pii_patient = "SSN_000_12_3456_PATIENT_DOB_1985"

    with TestClient(app) as client:
        # Case C1: Non-existent route with sensitive secret in path (404)
        resp1 = client.get(f"/v1/custom-items/{sensitive_path_secret}")
        assert resp1.status_code == 404
        assert sensitive_path_secret not in resp1.text
        body1 = resp1.json()
        # Instance must fall back to safe fixed '/errors'
        assert body1["instance"] == "/errors"

        # Case C2: Parameterized route with personal identifier in path segment
        resp2 = client.get(f"/v1/records/{sensitive_pii_patient}")
        assert resp2.status_code == 400
        assert sensitive_pii_patient not in resp2.text
        body2 = resp2.json()
        # Instance uses the safe trusted route template, NOT the personal identifier!
        assert body2["instance"] == "/v1/records/{record_id}"

    log_output = stream.getvalue()
    # Ensure neither sensitive secret nor PII is exposed in application log output
    assert sensitive_path_secret not in log_output
    assert sensitive_pii_patient not in log_output


def test_retained_header_behaviors_and_normalization_bypasses() -> None:
    """Correction D: Retained header validation prevents repeated encoding bypasses and controlled auth."""
    app = create_app()

    @app.get("/test/repeated-encoded-redirect")
    def repeated_encoded_redirect():
        # Repeated percent encoding: /%252f%252fevil.example
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={"Location": "/%252f%252fevil.example"},
        )

    @app.get("/test/repeated-encoded-backslash")
    def repeated_encoded_backslash():
        # Repeated percent encoding of backslash: /%255c%255cevil.example
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={"Location": "/%255c%255cevil.example"},
        )

    @app.get("/test/backslash-separator-combination")
    def backslash_separator_combination():
        # Mixed backslash and forward slash
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={"Location": "/\\/evil.example"},
        )

    @app.get("/test/upstream-uncontrolled-auth")
    def upstream_uncontrolled_auth():
        # Upstream challenge text forwarding attempt
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token", token="sk-upstream-secret-12345"'},
        )

    @app.get("/test/controlled-bearer-auth")
    def controlled_bearer_auth():
        # Pre-approved controlled challenge
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        )

    @app.get("/test/controlled-realm-auth")
    def controlled_realm_auth():
        # Pre-approved controlled challenge with realm
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": 'Bearer realm="llm-cost-autopilot"'},
        )

    @app.get("/test/retained-valid-location")
    def retained_valid_location():
        # Valid origin-relative path
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={"Location": "/v1/models"},
        )

    with TestClient(app) as client:
        # Repeated encoded redirect stripped
        r1 = client.get("/test/repeated-encoded-redirect")
        assert "location" not in r1.headers

        # Repeated encoded backslash stripped
        r2 = client.get("/test/repeated-encoded-backslash")
        assert "location" not in r2.headers

        # Mixed backslash separator stripped
        r3 = client.get("/test/backslash-separator-combination")
        assert "location" not in r3.headers

        # Upstream uncontrolled challenge stripped
        r4 = client.get("/test/upstream-uncontrolled-auth")
        assert "www-authenticate" not in r4.headers

        # Pre-approved controlled challenge preserved
        r5 = client.get("/test/controlled-bearer-auth")
        assert r5.headers["www-authenticate"] == "Bearer"

        r6 = client.get("/test/controlled-realm-auth")
        assert r6.headers["www-authenticate"] == 'Bearer realm="llm-cost-autopilot"'

        # Location headers are completely excluded from error responses to eliminate open-redirect risk
        r7 = client.get("/test/retained-valid-location")
        assert "location" not in r7.headers


# ==============================================================================
# 8. T012-C3-R2 Regression Tests (Structural Field Boundaries & Traceback Elimination)
# ==============================================================================


def test_structural_field_path_schema_boundary() -> None:
    """T012-C3-R2: Structural validation ensures fields cannot gain trust merely from final segment names."""
    app = create_app()

    class StrictInner(BaseModel):
        model_config = {"extra": "forbid"}
        tier_1: str = Field(min_length=1)

    class WrapperModel(BaseModel):
        model_config = {"extra": "forbid"}
        routing: StrictInner

    class DynamicDictModel(BaseModel):
        untrusted_container: dict[str, int]

    @app.post("/test/wrapper-endpoint")
    def wrapper_endpoint(payload: WrapperModel):
        return {"status": "ok"}

    @app.post("/test/dynamic-dict-endpoint")
    def dynamic_dict_endpoint(payload: DynamicDictModel):
        return {"status": "ok"}

    with TestClient(app) as client:
        # Case 1: Legitimate field in its correct request-model position is preserved
        r1 = client.post("/v1/completions", json={"prompt": ""})
        assert r1.status_code == 422
        assert r1.json()["errors"][0]["field"] == "prompt"

        # Case 2: Same field name ("prompt") in an untrusted nested dictionary is NOT trusted
        # Even though "prompt" is a known top-level field, inside untrusted_container it must NOT be trusted
        r2 = client.post("/test/dynamic-dict-endpoint", json={"untrusted_container": {"prompt": "not_an_int"}})
        assert r2.status_code == 422
        b2 = r2.json()
        assert b2["errors"][0]["field"] == "payload"

        # Case 3: Arbitrary ordinary keys are mapped to payload
        r3 = client.post("/test/dynamic-dict-endpoint", json={"untrusted_container": {"custom_client_ref_id": "not_an_int"}})
        assert r3.status_code == 422
        b3 = r3.json()
        assert "custom_client_ref_id" not in r3.text
        assert b3["errors"][0]["field"] == "payload"

        # Case 4: Credential-like keys are never reflected
        r4 = client.post(
            "/test/dynamic-dict-endpoint",
            json={"untrusted_container": {"sk-proj-stolen-credential-key-9988": "not_an_int"}},
        )
        assert r4.status_code == 422
        assert "sk-proj" not in r4.text
        assert r4.json()["errors"][0]["field"] == "payload"

        # Case 5: Nested paths cannot gain trust merely because final segment is in a global field set
        # ("routing", "tier_1") is valid and preserved:
        r5 = client.post("/test/wrapper-endpoint", json={"routing": {"tier_1": ""}})
        assert r5.status_code == 422
        assert r5.json()["errors"][0]["field"] == "routing.tier_1"

        # But extra unexpected key inside routing ("prompt") returns "payload":
        r6 = client.post("/test/wrapper-endpoint", json={"routing": {"tier_1": "valid", "prompt": "extra"}})
        assert r6.status_code == 422
        assert r6.json()["errors"][0]["field"] == "payload"


def test_exception_tracebacks_are_never_emitted_in_application_logs() -> None:
    """T012-C3-R2: Verify tracebacks and unredacted raw messages are completely eliminated from application logs."""
    stream = io.StringIO()
    # Even with log_level="DEBUG", application log output never emits raw exception messages or tracebacks
    settings = Settings(environment="production", log_level="DEBUG", postgres_password="test_production_pw")
    setup_logging(settings=settings, force_json=True, stream=stream)

    app = create_app()
    arbitrary_secret = "ENTERPRISE_INTERNAL_AUTH_SECRET_HEX_4a7b9c2d1e0f3a8b"

    @app.get("/test/debug-level-crash")
    def debug_crash():
        raise RuntimeError(f"Internal memory allocation failed with secret: {arbitrary_secret}")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/test/debug-level-crash")

    assert resp.status_code == 500
    assert arbitrary_secret not in resp.text

    log_output = stream.getvalue()
    # Raw secret must NEVER appear
    assert arbitrary_secret not in log_output
    # Raw exception message must NEVER appear
    assert "Internal memory allocation failed" not in log_output
    # Traceback must NEVER appear
    assert "Traceback" not in log_output
    assert "stacktrace" not in log_output
    # Classified metadata must be recorded
    assert "RuntimeError" in log_output


def test_location_header_excluded_from_error_responses() -> None:
    """T012-C3-R2: Location headers are completely excluded from error responses to eliminate open-redirect risk."""
    app = create_app()

    @app.get("/test/attempted-location-redirect")
    def attempted_location():
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={"Location": "/v1/models"},
        )

    @app.get("/test/attempted-open-redirect")
    def attempted_open_redirect():
        raise HTTPException(
            status_code=400,
            detail="Bad Request",
            headers={"Location": "https://malicious-site.example/steal"},
        )

    with TestClient(app) as client:
        r1 = client.get("/test/attempted-location-redirect")
        assert "location" not in r1.headers

        r2 = client.get("/test/attempted-open-redirect")
        assert "location" not in r2.headers


# ==============================================================================
# 9. T012-C3-R3 Regression Tests (Finalize Request Schema Allowlist)
# ==============================================================================


def test_removed_speculative_and_synthetic_fields_cannot_be_trusted() -> None:
    """T012-C3-R3: Verify that removed speculative Chat API fields and synthetic test fields cannot be trusted."""
    app = create_app()

    # Speculative OpenAI-compatible Chat API model (FEAT-06)
    class SpeculativeChatPayload(BaseModel):
        model: str
        messages: list[dict[str, str]]
        temperature: float
        max_tokens: int

    # Synthetic test-fixture model
    class SyntheticTestPayload(BaseModel):
        secret_key: str
        code: str
        pin: int
        tags: list[str]
        username: str
        token: str

    @app.post("/test/speculative-chat")
    def speculative_chat_endpoint(payload: SpeculativeChatPayload):
        return {"status": "ok"}

    @app.post("/test/synthetic-fixture")
    def synthetic_fixture_endpoint(payload: SyntheticTestPayload):
        return {"status": "ok"}

    with TestClient(app) as client:
        # Case 1: Speculative chat fields resolve strictly to "payload"
        r1 = client.post(
            "/test/speculative-chat",
            json={
                "model": 12345,
                "messages": "not_a_list",
                "temperature": "not_a_float",
                "max_tokens": "not_an_int",
            },
        )
        assert r1.status_code == 422
        b1 = r1.json()
        assert len(b1["errors"]) > 0
        for err in b1["errors"]:
            assert err["field"] == "payload", f"Expected 'payload' but got {err['field']}"

        # Case 2: Synthetic test-fixture fields resolve strictly to "payload"
        r2 = client.post(
            "/test/synthetic-fixture",
            json={
                "secret_key": 12345,
                "code": 12345,
                "pin": "not_an_int",
                "tags": "not_a_list",
                "username": 12345,
                "token": 12345,
            },
        )
        assert r2.status_code == 422
        b2 = r2.json()
        assert len(b2["errors"]) > 0
        for err in b2["errors"]:
            assert err["field"] == "payload", f"Expected 'payload' but got {err['field']}"

        # Case 3: Legitimate confirmed application paths remain trusted
        r3 = client.post("/v1/completions", json={"prompt": ""})
        assert r3.status_code == 422
        assert r3.json()["errors"][0]["field"] == "prompt"

        r4 = client.put("/v1/routing-config", json={"routing": {"tier_1": ""}})
        assert r4.status_code == 422
        assert r4.json()["errors"][0]["field"] == "routing"
